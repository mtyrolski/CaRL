"""Run one frozen local controller with interruptible primitive batches."""

import json
import time
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple, Protocol

from carl.icl.api import BudgetExceeded, RequestFailed
from carl.icl.boards import to_rows
from carl.icl.config import LocalModelSettings
from carl.icl.data_sources.sokoban import environment
from carl.icl.intent_domain import (
    Action, Intent, SokobanSnapshot, annotation_digest, annotation_json, decode_intent, predicate_truth, render_instruction,
)
from carl.icl.intents.generation.data import parse_json
from carl.icl.local_models import LocalRoleModel, bind_local_role
from carl.icl.types import JSONObject


SYSTEM = (
    'Choose actions for the current task using the observation and your last outcomes. '
    'Reply with one JSON object of the form {"actions":["UP","RIGHT"],"intent":"short optional goal"}. '
    "Use one to four action names from the supplied vocabulary. Stop the batch at a natural change in the task. "
    "The environment can interrupt a batch. Use the new observation and executed action history after an interrupt."
)
SOKOBAN_RULES = (
    "Rows increase DOWN and columns increase RIGHT. # is a wall, $ a box, * a box on a goal, . an empty goal, "
    "@ the player and + the player on a goal. Move into an adjacent box to push it one square if the far square is free."
)

ACTION_BATCH_SIZES = (1, 4)


def describe_batch_size(batch_size: int) -> str:
    """Describe the allowed number of actions consistently across prompts and validation."""
    if type(batch_size) is not int or batch_size not in ACTION_BATCH_SIZES:
        raise ValueError("Batch size must be 1 or 4")
    return "exactly one action" if batch_size == 1 else "one to four actions"


@dataclass(frozen=True)
class DirectLimits:
    """Limits on primitive execution and local controller calls."""

    decisions: int = 3
    primitive_actions: int = 6
    native_ticks: int = 8
    history: int = 6
    output_tokens: int = 96
    context_limit: int = 1024
    wall_seconds: float = 60.0
    batch_size: int = 4

    def __post_init__(self) -> None:
        if min(self.decisions, self.primitive_actions, self.native_ticks, self.history,
               self.output_tokens, self.context_limit, self.wall_seconds) <= 0:
            raise ValueError("Direct limits must be positive")
        describe_batch_size(self.batch_size)


@dataclass(frozen=True)
class DirectStep:
    native_action: str
    executed: bool
    native_ticks: int
    automatic_ticks: int
    no_op: bool
    progress_changed: bool
    terminal: bool


class TaskStatus(NamedTuple):
    solved: bool
    ended: bool


class DirectReason(StrEnum):
    DECISION_LIMIT = "decision_limit"
    WALL_LIMIT = "wall_limit"
    INFERENCE_LIMIT = "inference_limit"
    REQUEST_FAILED = "request_failed"
    RUNTIME_ERROR = "runtime_error"
    INVALID_RESPONSE = "invalid_response"
    PRESERVATION_VIOLATED = "preservation_violated"
    UNKNOWN = "unknown"
    SUCCESS = "success"
    EPISODE_ENDED = "episode_ended"
    ACTION_LIMIT = "action_limit"
    TICK_LIMIT = "tick_limit"
    LOOP_LIMIT = "loop_limit"
    AUTOMATIC_TICK = "automatic_tick"
    NO_OP = "no_op"
    REVISITED_STATE = "revisited_state"
    CHANGED_OBSERVATION = "changed_task_observation"
    BATCH_FINISHED = "batch_finished"


class DirectDomain(Protocol):
    """Separate native evaluation from the current public view shown to the controller."""

    rules: str
    action_names: tuple[str, ...]

    def observe(self) -> JSONObject: ...
    def check(self) -> tuple[bool | None, bool | None]: ...
    def loop_key(self) -> Hashable: ...
    def step(self, action: str) -> DirectStep: ...


class DirectRole(Protocol):
    def complete_chat(
        self, messages: Sequence[dict[str, str]], *, output_tokens: int, context_limit: int,
        on_payload: Callable[[JSONObject], None] | None = None,
    ) -> tuple[str, int, int]: ...


def _all(values: list[bool | None]) -> bool | None:
    if False in values:
        return False
    return None if None in values else True


class SokobanDirect:
    rules = SOKOBAN_RULES
    action_names = tuple(action.name for action in Action)

    def __init__(self, snapshot: SokobanSnapshot, intent: Intent) -> None:
        self.snapshot = snapshot
        self.intent = intent
        self.env = environment(snapshot.restore())

    def observe(self) -> JSONObject:
        rows = self.snapshot.rows
        y, x = next((row, col) for row, line in enumerate(rows) for col, tile in enumerate(line) if tile in "@+")
        neighbors = {}
        for name, dy, dx in (("UP", -1, 0), ("DOWN", 1, 0), ("LEFT", 0, -1), ("RIGHT", 0, 1)):
            row, col = y + dy, x + dx
            neighbors[name] = rows[row][col] if 0 <= row < len(rows) and 0 <= col < len(rows[0]) else "#"
        return {"rows": list(rows), "player": {"row": y, "col": x}, "adjacent_tiles": neighbors}

    def check(self) -> tuple[bool | None, bool | None]:
        visible = self.snapshot.observation
        return (_all([predicate_truth(p, visible) for p in self.intent["effects"]]),
                _all([predicate_truth(p, visible) for p in self.intent["preserve"]]))

    def assign_intent(self, requested: JSONObject) -> tuple[JSONObject, str]:
        self.intent = decode_intent(requested)
        return dict(self.intent), render_instruction(self.intent)

    def task_status(self) -> TaskStatus:
        return TaskStatus(bool(self.env.is_solved(self.snapshot.restore())), False)

    def checkpoint(self) -> tuple[str, JSONObject]:
        rows = list(self.snapshot.rows)
        return annotation_digest(annotation_json(rows).encode()), {"observation": rows}

    def loop_key(self) -> tuple[str, ...]:
        return self.snapshot.rows

    @staticmethod
    def _boxes(rows: tuple[str, ...]) -> set[tuple[int, int]]:
        return {(y, x) for y, line in enumerate(rows) for x, tile in enumerate(line) if tile in "$*"}

    def step(self, action: str) -> DirectStep:
        before = self.snapshot.rows
        board = self.env.next_state(self.snapshot.restore(), int(Action[action]))
        self.snapshot = SokobanSnapshot(tuple(to_rows(board)))
        after = self.snapshot.rows
        return DirectStep(action, True, 1, 0, before == after, self._boxes(before) != self._boxes(after),
                          self.env.is_solved(board))


def parse_batch(
    text: str, action_names: tuple[str, ...], *, batch_size: int = 4, strict: bool = False,
) -> tuple[list[str], str | None]:
    """Parse a bounded batch. The legacy format also accepts a fence, named actions and an intent."""
    count_description = describe_batch_size(batch_size)
    value = text.strip()
    if not strict and value.startswith("```json\n") and value.endswith("```"):
        value = value[len("```json\n"):-3].strip()
    payload = parse_json(value)
    allowed_fields = {"actions"} if strict else {"actions", "intent"}
    if not isinstance(payload, dict) or set(payload) - allowed_fields:
        raise ValueError("Expected one JSON object with only actions" if strict
                         else "Expected one JSON object with actions and optional intent")
    actions = payload.get("actions")
    if not isinstance(actions, list) or not 1 <= len(actions) <= batch_size:
        raise ValueError(f"Expected {count_description}")
    names = []
    for action in actions:
        name = action
        if not strict:
            if isinstance(action, dict) and set(action) == {"name"}:
                name = action["name"]
            if isinstance(name, str):
                name = name.upper()
        if not isinstance(name, str) or name not in action_names:
            raise ValueError("Action outside the supplied vocabulary")
        names.append(name)
    intent = payload.get("intent")
    if intent is not None and not isinstance(intent, str):
        raise ValueError("Intent must be short text")
    return names, intent.strip()[:160] if intent else None


def load_direct_controller(path: Path) -> tuple[LocalRoleModel, JSONObject]:
    """Pin an unadapted pipeline without weakening the Sokoban adapter checks."""
    import torch

    config = json.loads(path.read_text(encoding="utf-8"))
    settings = LocalModelSettings.model_validate(config["local"])
    if settings.adapter is not None:
        raise ValueError("The cross-domain direct protocol requires base weights")
    threads = int(config["threads"])
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(73)
    started = time.perf_counter()
    role = bind_local_role(settings, "policy")
    return role, {
        "model_id": config["model_id"], "requested_model_id": config.get("requested_model_id", config["model_id"]),
        "threads": torch.get_num_threads(), "seed": 73, "identity": role.identity(),
        "binding_seconds": time.perf_counter() - started,
    }


def run_direct(
    role: DirectRole, domain: DirectDomain, public_task: JSONObject, limits: DirectLimits,
    *, render_messages: Callable[[JSONObject], list[dict[str, str]]] | None = None,
    strict_actions: bool = False,
) -> JSONObject:
    """Record the exact model call, applied actions and interrupted suffix for each decision."""
    if domain.check() != (False, True):
        raise ValueError("Direct validation must begin with an unmet task and verified invariants")
    memory: list[JSONObject] = []
    decisions: list[JSONObject] = []
    own_intent = None
    feedback = None
    visited = {domain.loop_key()}
    executed = native_ticks = automatic_ticks = no_ops = loops = errors = requested = 0
    stop = DirectReason.DECISION_LIMIT
    started = time.perf_counter()
    for _ in range(limits.decisions):
        if time.perf_counter() - started >= limits.wall_seconds:
            stop = DirectReason.WALL_LIMIT
            break
        query = {
            "observation": domain.observe(), "public_task": public_task, "action_names": domain.action_names,
            "history": memory[-limits.history:], "previous_intent": own_intent, "feedback": feedback,
        }
        if render_messages is None:
            messages = [
                {"role": "system", "content": SYSTEM + "\n" + domain.rules},
                {"role": "user", "content": json.dumps(query, separators=(",", ":"), ensure_ascii=False)},
            ]
        else:
            query["previous_interrupt"] = decisions[-1].get("interrupt") if decisions else None
            messages = render_messages(query)
        payload: JSONObject = {}
        decision: JSONObject = {"query": query, "payload": payload, "steps": []}
        decisions.append(decision)
        call_start = time.perf_counter()
        try:
            raw, inputs, outputs = role.complete_chat(
                messages, output_tokens=limits.output_tokens, context_limit=limits.context_limit, on_payload=payload.update,
            )
        except (BudgetExceeded, RequestFailed) as error:
            errors += 1
            stop = DirectReason.INFERENCE_LIMIT if isinstance(error, BudgetExceeded) else DirectReason.REQUEST_FAILED
            decision.update(error=str(error), latency_seconds=time.perf_counter() - call_start)
            break
        except (OSError, RuntimeError, ValueError) as error:
            errors += 1
            stop = DirectReason.RUNTIME_ERROR
            decision.update(error=str(error), latency_seconds=time.perf_counter() - call_start)
            break
        decision.update(response=raw, input_tokens=inputs, output_tokens=outputs, latency_seconds=time.perf_counter() - call_start)
        try:
            actions, own_intent = parse_batch(raw, domain.action_names, batch_size=limits.batch_size, strict=strict_actions)
        except (TypeError, ValueError) as error:
            errors += 1
            feedback = "Previous response had invalid action JSON. Use the requested format and names."
            decision.update(error=str(error), interrupt=DirectReason.INVALID_RESPONSE.value)
            continue
        feedback = None
        requested += len(actions)
        decision["actions"] = actions
        decision["own_intent"] = own_intent
        for index, action in enumerate(actions):
            if time.perf_counter() - started >= limits.wall_seconds:
                stop = DirectReason.WALL_LIMIT
                decision.update(interrupt=stop.value, discarded_suffix=actions[index:], observation_after_interrupt=domain.observe())
                break
            step = domain.step(action)
            executed += int(step.executed)
            native_ticks += step.native_ticks
            automatic_ticks += step.automatic_ticks
            no_ops += int(step.no_op and step.executed)
            key = domain.loop_key()
            repeated = key in visited and not step.no_op and step.executed
            loops += int(repeated)
            visited.add(key)
            hits, preserves = domain.check()
            memory.append({"action": action, "applied": step.native_action, "no_op": step.no_op, "executed": step.executed})
            decision["steps"].append({
                **memory[-1], "native_ticks": step.native_ticks, "automatic_ticks": step.automatic_ticks,
                "effect_holds": hits, "preservation_holds": preserves, "revisited_state": repeated,
            })
            terminal = next((reason for reached, reason in (
                (preserves is False, DirectReason.PRESERVATION_VIOLATED),
                (preserves is None or step.native_ticks != 1, DirectReason.UNKNOWN),
                (hits is True, DirectReason.SUCCESS),
                (step.terminal, DirectReason.EPISODE_ENDED),
                (executed >= limits.primitive_actions, DirectReason.ACTION_LIMIT),
                (native_ticks >= limits.native_ticks, DirectReason.TICK_LIMIT),
                (loops >= 2, DirectReason.LOOP_LIMIT),
            ) if reached), None)
            interrupt = terminal or next((reason for triggered, reason in (
                (step.automatic_ticks, DirectReason.AUTOMATIC_TICK),
                (step.no_op, DirectReason.NO_OP),
                (repeated, DirectReason.REVISITED_STATE),
                (step.progress_changed, DirectReason.CHANGED_OBSERVATION),
            ) if triggered), None)
            if interrupt is not None:
                decision.update(interrupt=interrupt.value, discarded_suffix=actions[index + 1:],
                                observation_after_interrupt=domain.observe())
                if terminal is not None:
                    stop = terminal
                break
        else:
            decision.update(interrupt=DirectReason.BATCH_FINISHED.value, discarded_suffix=[])
        if stop != DirectReason.DECISION_LIMIT:
            break
    success = stop == DirectReason.SUCCESS
    return {
        "success": success, "stop": stop.value, "errors": errors, "loops": loops, "executed_no_ops": no_ops,
        "requested_primitives": requested, "executed_primitives": executed, "native_ticks": native_ticks,
        "automatic_ticks": automatic_ticks, "elapsed_seconds": time.perf_counter() - started,
        "input_tokens": sum(d.get("input_tokens", 0) for d in decisions),
        "output_tokens": sum(d.get("output_tokens", 0) for d in decisions),
        "decisions": decisions, "role_calls": {"policy": len(decisions), "generator": 0, "value": 0},
        "first_verified_hit_primitives": executed if success else None,
    }
