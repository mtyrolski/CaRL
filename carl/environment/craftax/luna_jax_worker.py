"""Use an observation-only program worker on the installed Craftax 1.1.0 JAX environment."""

import ctypes as C
import hashlib
import struct
import subprocess
from pathlib import Path

import numpy as np

from carl.environment.craftax import CraftaxAdapter
from carl.environment.craftax.luna_full_worker import (
    CODES, HORIZON, REVISION, STUDY, VENDOR, Execution, parse_view,
)
from carl.environment.craftax.program_worker import ITEMS

ACTOR = STUDY / "libcraftax-luna-actor.so"


def build_jax_actor(library: Path = ACTOR) -> Path:
    vendor = VENDOR.resolve()
    head = subprocess.check_output(["git", "-C", vendor, "rev-parse", "HEAD"], text=True).strip()
    if head != REVISION:
        raise ValueError(f"Unexpected Craftax program revision: {head}")
    subprocess.run(["git", "-C", vendor, "diff", "--quiet", "HEAD", "--", "policies/optimized_extension"], check=True)
    policy = vendor / "policies/optimized_extension"
    library.parent.mkdir(parents=True, exist_ok=True)
    temporary = library.with_suffix(".build.so")
    subprocess.run(["clang-11", "-O3", "-std=c11", "-fPIC", "-shared", "-ffp-contract=off", "-I", policy,
                    Path(__file__).with_name("luna_jax_actor.c"), policy / "full_policy.c", "-o", temporary, "-lm"],
                   check=True)
    temporary.replace(library)
    return library


def compact(symbolic: np.ndarray) -> bytes:
    """Pack public one-hot tiles, items, visibility and five entity classes."""
    flat = np.asarray(symbolic, dtype=np.float32)
    cells = flat[:-51].reshape(99, 83)
    visibility = cells[:, -1] > .5
    mobs = cells[:, 42:82].reshape(99, 5, 8)
    record = np.empty((99, 8), dtype=np.uint8)
    record[:, 0] = cells[:, :37].argmax(axis=1) * visibility
    record[:, 1] = (1 + cells[:, 37:42].argmax(axis=1)) * visibility
    record[:, 2] = visibility
    record[:, 3:] = (1 + mobs.argmax(axis=2)) * (mobs.max(axis=2) > .5)
    return record.tobytes() + flat[-51:].astype("<f4", copy=False).tobytes()


def primitives_status(record: bytes) -> tuple[float, int, int, bool]:
    tail = struct.unpack_from("<51f", record, 792)
    threats = sum(bool(record[i] or record[i + 2] or record[i + 3]) for i in range(3, 792, 8))
    return round(tail[22] * 10, 4), round(tail[48] * 10), threats, tail[50] > .5


class JaxLunaWorker:
    def __init__(self, library: Path = ACTOR):
        self.adapter = CraftaxAdapter(map_size=48, max_steps=HORIZON)
        self.actor = C.CDLL(str(library.resolve()))
        actor = self.actor
        actor.luna_actor_bytes.restype = C.c_size_t
        actor.luna_actor_reset.argtypes = (C.c_void_p,)
        actor.luna_actor_reset.restype = None
        actor.luna_actor_goal.argtypes = (C.c_void_p, C.c_char_p, C.c_int)
        actor.luna_actor_goal.restype = C.c_int
        actor.luna_actor_hit.argtypes = (C.c_char_p, C.c_char_p)
        actor.luna_actor_hit.restype = C.c_int
        actor.luna_actor_choose.argtypes = (C.c_void_p, C.c_char_p, C.c_float)
        actor.luna_actor_choose.restype = C.c_int
        actor.luna_actor_commit.argtypes = (C.c_void_p, C.c_char_p, C.c_float, C.c_int)
        actor.luna_actor_commit.restype = None
        self.size = actor.luna_actor_bytes()
        jax = self.adapter._jax
        env, params = self.adapter._env, self.adapter._params

        @jax.jit
        def step(key, state, action):
            key, step_key = jax.random.split(key)
            view, state, reward, done, _ = env.step(step_key, state, action, params)
            metrics = jax.numpy.stack((state.timestep, state.boss_progress, state.achievements.sum(), state.achievements[49]))
            return key, state, view, reward, done, metrics

        self.step = step

    def reset(self, seed: int) -> "JaxLunaRun":
        return JaxLunaRun(self, seed)

    def view(self, run: "JaxLunaRun") -> dict:
        view = parse_view(run.record)
        status = run.status()
        view.update({key: status[key] for key in (
            "tick", "floor", "deepest", "health", "food", "drink", "energy", "mana", "strength",
            "dexterity", "experience", "inventory", "armour", "spells", "ladder_open",
        )})
        return view

    def execute(self, run: "JaxLunaRun", mode: str, goal: str, actions: list[str], cap: int, guard: int) -> Execution:
        start_hits = run.hits
        boss_goal = goal == "boss:hit"
        target = goal.encode() if goal and not boss_goal else None
        expedition = goal.startswith("floor:") and goal[6:].isdigit() and int(goal[6:]) > run.floor
        if not self.actor.luna_actor_goal(run.policy, target, mode == "work" and not expedition):
            raise ValueError("Unknown goal or unsupported grammar")
        tape = bytearray()
        low = run.health
        interrupted = False
        while True:
            if run.won:
                status = "win"
            elif run.health <= 0:
                status = "death"
            elif run.health < guard:
                status = "preserve"
            elif ((boss_goal and run.hits > start_hits) or
                  (target and self.actor.luna_actor_hit(run.record, target))):
                status = "hit"
            elif interrupted:
                status = "interrupted"
            elif len(tape) >= cap or run.done:
                status = "window"
            else:
                if mode == "act":
                    action = CODES[actions[len(tape)]]
                    self.actor.luna_actor_commit(run.policy, run.record, run.reward, action)
                else:
                    action = self.actor.luna_actor_choose(run.policy, run.record, run.reward)
                    if action == -1:
                        status = "strike_handoff"
                        break
                before = (run.health, run.floor, run.threats, run.vulnerable, run.hits)
                tape.append(action)
                run.advance(action)
                low = min(low, run.health)
                if mode == "act":
                    health, floor, threats, vulnerable, hits = before
                    interrupted = (run.health < health or run.floor != floor or run.threats > threats
                                   or run.vulnerable != vulnerable or run.hits != hits)
                continue
            break
        self.actor.luna_actor_goal(run.policy, None, 0)
        return Execution(status, low, bytes(tape))


class JaxLunaRun:
    def __init__(self, worker: JaxLunaWorker, seed: int):
        self.worker = worker
        snapshot = worker.adapter.reset(seed)
        self.key = snapshot._key
        self.state = snapshot._state
        self.record = compact(snapshot._symbolic)
        self.health, self.floor, self.threats, self.vulnerable = primitives_status(self.record)
        self.policy = C.create_string_buffer(worker.size)
        worker.actor.luna_actor_reset(self.policy)
        self.deepest = self.floor
        self.tick = self.hits = self.achievements = 0
        self.won = self.done = False
        self.reward = self.score = 0.0

    def advance(self, action: int) -> None:
        self.key, self.state, view, reward, done, stats = self.worker.step(self.key, self.state, np.int32(action))
        self.tick, self.hits, self.achievements, won = map(int, np.asarray(stats))
        self.record = compact(view)
        self.health, self.floor, self.threats, self.vulnerable = primitives_status(self.record)
        self.reward = float(reward)
        self.score += self.reward
        self.won, self.done = bool(won), bool(done)
        self.deepest = max(self.deepest, self.floor)

    def status(self) -> dict:
        s = struct.unpack_from("<51f", self.record, 792)
        inventory = [round(s[i] * s[i] * 100) for i in range(10)] + [round(s[10] * 2), round(s[11] * 4), round(s[12] * 4)]
        return {
            "tick": self.tick, "floor": self.floor, "deepest": self.deepest, "health": self.health,
            "won": int(self.won), "done": int(self.done), "hits": self.hits, "achievements": self.achievements,
            "ladder_open": int(s[49] > .5), "score": round(self.score, 6),
            "food": round(s[23] * 10), "drink": round(s[24] * 10), "energy": round(s[25] * 10), "mana": round(s[26] * 10),
            "experience": round(s[27] * 10), "dexterity": round(s[28] * 10), "strength": round(s[29] * 10),
            "inventory": dict(zip(ITEMS, inventory, strict=True)), "armour": [round(x * 2) for x in s[35:39]],
            "spells": [int(x > .5) for x in s[46:48]],
        }

    def world_hash(self) -> str:
        digest = hashlib.sha256()
        for value in self.worker.adapter._jax.tree_util.tree_leaves((self.state, self.key)):
            value = np.asarray(value)
            digest.update(value.dtype.str.encode())
            digest.update(str(value.shape).encode())
            digest.update(value.tobytes())
        return digest.hexdigest()

    def snapshot_hash(self) -> str:
        return hashlib.sha256(self.world_hash().encode() + self.policy.raw + struct.pack("<d", self.reward)).hexdigest()

    def apply_actions(self, tape: bytes) -> None:
        for action in tape:
            if self.done:
                raise ValueError("A recorded action follows the native JAX terminal")
            self.advance(action)
