"""Pinned, CPU-only Craftax Full C worker, separate from the JAX adapter."""

import ctypes as C
import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

REVISION = "6ae61ea54eb5b495bc7aab564e39ba04dc96994d"
ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "analysis/icl/offline_pilot/craftax_luna/cheap_luna_20261129"
VENDOR = STUDY / "vendor/craftax-program-policies"
LIBRARY = STUDY / "libcraftax-program.so"
HORIZON = 100_000
ITEMS = ("wood", "stone", "coal", "iron", "diamond", "sapphire", "ruby", "sapling",
         "torches", "arrows", "books", "pickaxe", "sword")
_INTS = ("tick", "floor", "deepest", "won", "done", "ladder_open", "down_known", "food", "drink",
         "energy", "mana", "strength", "dexterity", "experience")


def build_program_worker(vendor: Path = VENDOR, library: Path = LIBRARY) -> Path:
    """Compile the reviewed, pinned source without changing either repository."""
    vendor, library = vendor.resolve(), library.resolve()
    commit = subprocess.check_output(["git", "-C", vendor, "rev-parse", "HEAD"], text=True).strip()
    if commit != REVISION:
        raise ValueError(f"Unexpected local Craftax policy revision: {commit}")
    subprocess.run(["git", "-C", vendor, "diff", "--quiet", "HEAD", "--", "engine", "policies/optimized_extension"], check=True)
    engine = vendor / "engine"
    policy = vendor / "policies/optimized_extension"
    library.parent.mkdir(parents=True, exist_ok=True)
    temp = library.with_suffix(".build.so")
    subprocess.run(
        ["clang-11", "-O3", "-std=c11", "-fPIC", "-shared", "-ffp-contract=off",
         "-I", engine, "-I", policy, Path(__file__).with_suffix(".c"), policy / "full_policy.c",
         "-o", temp, "-lm", "-lpthread"], check=True,
    )
    temp.replace(library)
    return library


class _Status(C.Structure):
    _fields_ = [
        *((key, C.c_int) for key in _INTS),
        ("inventory", C.c_int * len(ITEMS)), ("armour", C.c_int * 4), ("spells", C.c_int * 2),
        ("hits", C.c_int), ("achievements", C.c_int), ("health", C.c_float), ("score", C.c_double),
    ]


class _Roll(C.Structure):
    _fields_ = [("actions", C.c_int), ("hit", C.c_int), ("preserved", C.c_int), ("min_health", C.c_float)]


@dataclass(frozen=True)
class ProgramRoll:
    actions: int
    hit: bool
    preserved: bool
    min_health: float
    tape: bytes


class ProgramWorker:
    def __init__(self, library: Path = LIBRARY):
        self.library = library.resolve()
        self.native = C.CDLL(str(self.library))
        fn = self.native
        fn.program_episode_bytes.restype = fn.program_world_bytes.restype = C.c_size_t
        fn.program_init.restype = fn.program_reset.restype = fn.program_fork.restype = fn.program_status.restype = None
        fn.program_reset.argtypes = fn.program_fork.argtypes = (C.c_void_p, C.c_uint32)
        fn.program_status.argtypes = (C.c_void_p, C.POINTER(_Status))
        fn.program_roll.argtypes = (C.c_void_p, C.c_int, C.c_char_p, C.c_int, C.c_float, C.c_void_p, C.POINTER(_Roll))
        fn.program_roll.restype = C.c_int
        fn.program_apply.argtypes = (C.c_void_p, C.c_void_p, C.c_int)
        fn.program_apply.restype = C.c_int
        fn.program_init()
        self.size = fn.program_episode_bytes()
        self.world_size = fn.program_world_bytes()

    def reset(self, seed: int) -> "ProgramRun":
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Craftax C seeds are unsigned 32-bit integers")
        run = ProgramRun(self)
        self.native.program_reset(run.buffer, seed)
        return run


class ProgramRun:
    def __init__(self, worker: ProgramWorker):
        self.worker = worker
        self.buffer = C.create_string_buffer(worker.size)

    def copy(self) -> "ProgramRun":
        trial = ProgramRun(self.worker)
        C.memmove(trial.buffer, self.buffer, self.worker.size)
        return trial

    def fork(self, salt: int) -> "ProgramRun":
        if type(salt) is not int or not 0 <= salt < 2**32:
            raise ValueError("A fork requires an unsigned 32-bit key salt")
        trial = self.copy()
        self.worker.native.program_fork(trial.buffer, salt)
        return trial

    def world_hash(self) -> str:
        return hashlib.sha256(C.string_at(self.buffer, self.worker.world_size)).hexdigest()

    def snapshot_hash(self) -> str:
        return hashlib.sha256(self.buffer.raw).hexdigest()

    def status(self) -> dict:
        row = _Status()
        self.worker.native.program_status(self.buffer, C.byref(row))
        return {
            **{key: getattr(row, key) for key in _INTS},
            "health": round(row.health, 4), "hits": row.hits, "achievements": row.achievements,
            "score": round(row.score, 6), "inventory": dict(zip(ITEMS, row.inventory, strict=True)),
            "armour": list(row.armour), "spells": list(row.spells),
        }

    def roll(self, *, cap: int, goal: str | None = None, deliberate: bool = False,
             preserve_health: float = 0.0, capture: bool = False) -> ProgramRoll:
        if type(cap) is not int or not 0 <= cap <= HORIZON:
            raise ValueError("Invalid Craftax C action horizon")
        out = _Roll()
        tape = C.create_string_buffer(cap) if capture else None
        target = goal.encode("ascii") if goal is not None else None
        valid = self.worker.native.program_roll(self.buffer, cap, target, deliberate, preserve_health, tape, C.byref(out))
        if not valid:
            raise ValueError(f"Invalid native single-stage goal: {goal!r}")
        return ProgramRoll(out.actions, bool(out.hit), bool(out.preserved), round(out.min_health, 4),
                           tape.raw[:out.actions] if tape is not None else b"")

    def apply_actions(self, tape: bytes) -> None:
        count = self.worker.native.program_apply(self.buffer, tape, len(tape))
        if count != len(tape):
            raise ValueError(f"Invalid recorded action or terminal at index {count}")
