"""CPU bridge for full-game intents and model-authored Craftax action batches."""

import ctypes as C
import struct
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from carl.environment.craftax.program_worker import HORIZON, REVISION, ROOT, VENDOR, ProgramRun, ProgramWorker

STUDY = ROOT / "analysis/icl/offline_pilot/craftax_luna/luna_player_20261129"
LIBRARY = STUDY / "libcraftax-luna.so"
ACTIONS = (
    "NOOP", "LEFT", "RIGHT", "UP", "DOWN", "DO", "SLEEP", "PLACE_STONE", "PLACE_TABLE", "PLACE_FURNACE",
    "PLACE_PLANT", "MAKE_WOOD_PICKAXE", "MAKE_STONE_PICKAXE", "MAKE_IRON_PICKAXE", "MAKE_WOOD_SWORD",
    "MAKE_STONE_SWORD", "MAKE_IRON_SWORD", "REST", "DESCEND", "ASCEND", "MAKE_DIAMOND_PICKAXE",
    "MAKE_DIAMOND_SWORD", "MAKE_IRON_ARMOUR", "MAKE_DIAMOND_ARMOUR", "SHOOT_ARROW", "MAKE_ARROW",
    "CAST_FIREBALL", "CAST_ICEBALL", "PLACE_TORCH", "DRINK_POTION_RED", "DRINK_POTION_GREEN",
    "DRINK_POTION_BLUE", "DRINK_POTION_PINK", "DRINK_POTION_CYAN", "DRINK_POTION_YELLOW", "READ_BOOK",
    "ENCHANT_SWORD", "ENCHANT_ARMOUR", "MAKE_TORCH", "LEVEL_UP_DEXTERITY", "LEVEL_UP_STRENGTH",
    "LEVEL_UP_INTELLIGENCE", "ENCHANT_BOW",
)
CODES = {action: i for i, action in enumerate(ACTIONS)}
TILES = (
    ("?", "unknown"), ("X", "boundary"), (".", "grass"), ("~", "water"), ("#", "stone"),
    ("T", "tree"), ("w", "wood"), (",", "path"), ("c", "coal"), ("i", "iron"), ("d", "diamond"),
    ("+", "table"), ("F", "furnace"), (":", "sand"), ("L", "lava"), ("p", "plant"), ("f", "ripe plant"),
    ("W", "wall"), ("?", "darkness"), ("m", "moss"), ("s", "stalagmite"), ("S", "sapphire"),
    ("R", "ruby"), ("C", "chest"), ("O", "fountain"), ("H", "fire grass"), ("I", "ice grass"),
    ("g", "gravel"), ("t", "fire tree"), ("b", "ice shrub"), ("E", "fire table"), ("J", "ice table"),
    ("B", "Necromancer"), ("1", "grave"), ("2", "grave"), ("3", "grave"), ("V", "vulnerable boss"),
)
OBJECTS = (("", ""), ("*", "torch"), (">", "down ladder"), ("<", "up ladder"), ("x", "locked down ladder"))
MOBS = (("M", "melee"), ("a", "passive"), ("r", "ranged"), ("!", "enemy missile"), ("-", "own missile"))
MODES = {"work": 0, "act": 1, "wave": 2}
REASONS = ("window", "hit", "preserve", "death", "win", "strike_handoff", "interrupted")


def build_luna_worker(vendor: Path = VENDOR, library: Path = LIBRARY) -> Path:
    vendor, library = vendor.resolve(), library.resolve()
    head = subprocess.check_output(["git", "-C", vendor, "rev-parse", "HEAD"], text=True).strip()
    if head != REVISION:
        raise ValueError(f"Unexpected Craftax program revision: {head}")
    subprocess.run(["git", "-C", vendor, "diff", "--quiet", "HEAD", "--", "engine", "policies/optimized_extension"],
                   check=True)
    engine, policy = vendor / "engine", vendor / "policies/optimized_extension"
    library.parent.mkdir(parents=True, exist_ok=True)
    temp = library.with_suffix(".build.so")
    subprocess.run(
        ["clang-11", "-O3", "-std=c11", "-fPIC", "-shared", "-ffp-contract=off", "-I", engine, "-I", policy,
         Path(__file__).with_suffix(".c"), policy / "full_policy.c", "-o", temp, "-lm", "-lpthread"], check=True,
    )
    temp.replace(library)
    return library


class _Roll(C.Structure):
    _fields_ = [("actions", C.c_int), ("reason", C.c_int), ("min_health", C.c_float)]


@dataclass(frozen=True)
class Execution:
    reason: str
    min_health: float
    tape: bytes


class LunaWorker(ProgramWorker):
    def __init__(self, library: Path = LIBRARY):
        super().__init__(library)
        self.native.luna_public_observation.argtypes = (C.c_void_p, C.c_void_p)
        self.native.luna_public_observation.restype = None
        self.native.luna_execute.argtypes = (
            C.c_void_p, C.c_int, C.c_int, C.c_char_p, C.c_void_p, C.c_float, C.c_void_p, C.POINTER(_Roll),
        )
        self.native.luna_execute.restype = C.c_int

    def view(self, run: ProgramRun) -> dict:
        native = C.create_string_buffer(996)
        self.native.luna_public_observation(run.buffer, native)
        view = parse_view(native.raw)
        status = run.status()
        view.update({key: status[key] for key in (
            "tick", "floor", "deepest", "health", "food", "drink", "energy", "mana", "strength",
            "dexterity", "experience", "inventory", "armour", "spells", "ladder_open",
        )})
        return view

    def execute(self, run: ProgramRun, mode: str, goal: str, actions: list[str], cap: int, guard: int) -> Execution:
        if mode not in MODES or not isinstance(goal, str) or not goal.isascii() or type(cap) is not int or not 0 <= cap <= HORIZON:
            raise ValueError("Invalid native tool arguments")
        pending = bytes(CODES[action] for action in actions)
        if mode == "act" and cap != len(pending):
            raise ValueError("Manual action tape differs from its horizon")
        tape = C.create_string_buffer(cap)
        result = _Roll()
        ret = self.native.luna_execute(run.buffer, MODES[mode], cap, goal.encode(), pending, guard, tape, C.byref(result))
        if not ret:
            raise ValueError("Unknown goal or unsupported grammar")
        return Execution(REASONS[result.reason], round(result.min_health, 4), tape.raw[:result.actions])


def parse_view(record: bytes) -> dict:
    scalars = struct.unpack_from("<51f", record, 792)
    facing = next((i for i in range(4) if scalars[31 + i] > 0.5), 2) + 1
    facing_index = 49 + (0, -1, 1, -11, 11)[facing]
    cells = [record[i:i + 8] for i in range(0, 792, 8)]
    visible = Counter()
    grid = []
    for i, (block, obj, light, *mobs) in enumerate(cells):
        tile, name = TILES[block]
        item, item_name = OBJECTS[max(0, obj - 1)]
        if not light:
            grid.append("?")
            continue
        if i == 49:
            grid.append("@")
        else:
            grid.append(next((sym for count, (sym, _) in zip(mobs, MOBS, strict=True) if count), item or tile))
        visible.update([item_name or name])
    block, obj, light, *_ = cells[facing_index]
    boss_vulnerable = scalars[50] > 0.5
    return {
        "view": ["".join(grid[start:start + 11]) for start in range(0, 99, 11)],
        "face": ACTIONS[facing],
        "front": OBJECTS[max(0, obj - 1)][1] or TILES[block][1] if light else "unknown",
        "underfoot": OBJECTS[max(0, cells[49][1] - 1)][1],
        "visible": sorted(visible),
        "sleeping": scalars[44] > 0.5,
        "resting": scalars[45] > 0.5,
        "boss_vulnerable": boss_vulnerable,
        "boss_in_front": boss_vulnerable and block in (32, 36),
        "items": {"bow": bool(scalars[15]), "sword_enchant": round(scalars[13]),
                  "potions": [round(x * x * 100) for x in scalars[16:22]]},
    }
