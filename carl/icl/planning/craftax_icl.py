"""Shared public view, prompts and direct Craftax ICL execution."""

import json
import re
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from carl.environment.craftax import CraftaxAdapter, CraftaxSnapshot
from carl.environment.craftax import adapter as native_adapter
from carl.icl import api, experiment_api, local_models
from carl.icl.config import ModelSettings
from carl.icl.experiment_api import ExperimentAPI
from carl.icl.intents.generation.data import file_sha256
from carl.icl.planning import local_direct
from carl.icl.planning.craftax_tasks import CraftaxTask, conjunction
from carl.icl.planning.local_direct import DirectReason, DirectStep, describe_batch_size
from carl.icl.policy_relative.labels import contract_hash
from carl.icl.types import JSONObject

VIEW_VERSION = "craftax-early-visible-v1"
ACTIONS = ("DO", "UP", "DOWN", "LEFT", "RIGHT", "PLACE_TABLE", "MAKE_WOOD_PICKAXE", "MAKE_STONE_PICKAXE", "NOOP")
DIRECTIONS = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}
CENTER = (4, 5)
INVENTORY = ("wood", "stone", "pickaxe")
VITALS = ("health", "food", "drink", "energy")
STATUSES = ("sleeping", "resting")
NATIVE_TERRAIN = {
    **dict.fromkeys(("GRASS", "PATH", "SAND", "GRAVEL", "FIRE_GRASS", "ICE_GRASS"), "."),
    **dict.fromkeys(("TREE", "FIRE_TREE", "ICE_SHRUB"), "t"),
    **dict.fromkeys(("STONE", "STALAGMITE"), "s"),
    **dict.fromkeys(("COAL", "IRON", "DIAMOND", "RUBY", "SAPPHIRE"), "o"),
    **dict.fromkeys(("WATER", "FOUNTAIN"), "~"),
    **dict.fromkeys(("WALL", "WALL_MOSS"), "#"),
    **dict.fromkeys(("UNKNOWN", "INVALID", "OUT_OF_BOUNDS", "DARKNESS"), "?"),
    "CRAFTING_TABLE": "c", "LAVA": "l",
}
GLYPH_TERRAIN = {
    "grass or path": ".", "sand": ".", "gravel": ".", "fire grass": ".", "ice grass": ".",
    "tree": "t", "fire tree": "t", "ice shrub": "t", "stone": "s", "stalagmite": "s",
    "water": "~", "fountain": "~", "wall": "#", "mossy wall": "#", "lava": "l",
    "crafting table": "c",
}
GLYPH_TIERS = {"none": 0, "wood": 1, "stone": 2, "iron": 3, "diamond": 4}
GLYPH_ACTIONS = {
    **{f"MOVE_{direction}": direction for direction in DIRECTIONS},
    "MAKE_IRON_ARMOR": "MAKE_IRON_ARMOUR", "MAKE_DIAMOND_ARMOR": "MAKE_DIAMOND_ARMOUR",
    "ENCHANT_ARMOR": "ENCHANT_ARMOUR",
}
INTERRUPTION_FEEDBACK = {
    DirectReason.NO_OP: "The last action had no effect. Check the facing, terrain and inventory.",
    DirectReason.REVISITED_STATE: "The last action returned to an earlier state. Choose a different next action.",
    DirectReason.CHANGED_OBSERVATION: "The task observation changed. Use the current view to choose the next action.",
    DirectReason.AUTOMATIC_TICK: "The world advanced on its own. Read the current view before acting.",
}


def dump(value: Any) -> str:
    """Serialize the literal text shown to the controller."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def early_view(
    tiles: list[list[str]], facing: str, inventory: Mapping[str, int], values: Mapping[str, Any],
) -> JSONObject:
    if len(tiles) != 9 or any(len(row) != 11 for row in tiles) or facing not in DIRECTIONS:
        raise ValueError("Expected a 9 by 11 player-centred Craftax view and a valid facing")
    row, col = CENTER
    tiles[row][col] = "@"
    return {
        "version": VIEW_VERSION, "tiles": ["".join(line) for line in tiles], "facing": facing,
        "inventory": {name: inventory[name] for name in INVENTORY},
        **{name: int(values[name]) for name in VITALS}, **{name: values[name] for name in STATUSES},
    }


def native_view(visible: Mapping[str, Any]) -> JSONObject:
    """Reduce the visible native crop to the same representation as the ICL bank."""
    tiles = [[NATIVE_TERRAIN.get(tile, "+") for tile in row] for row in visible["tiles"]]
    for row, col, _ in (*visible["items"], *visible["entities"]):
        tiles[row][col] = "!"
    return early_view(tiles, visible["facing"], visible["inventory"], visible)


def glyphbench_view(observation: str) -> JSONObject:
    """Map the recorded renderer's own legend without inferring obscured terrain."""
    grid, description = observation.split("\n\n", 1)
    status, legend = description.split("\n--- Legend ---\n")
    names = dict(line.split(" — ", 1) for line in legend.splitlines() if " — " in line)

    def glyph(symbol: str) -> str:
        if symbol == " " or symbol not in names:
            return "?"
        name = names[symbol]
        if name.endswith(" ore"):
            return "o"
        return GLYPH_TERRAIN.get(name, "!")

    def read(pattern: str) -> str:
        match = re.search(pattern, status, re.MULTILINE)
        if match is None:
            raise ValueError(f"Missing GlyphBench field matching {pattern}")
        return match[1]

    facing = read(r"\bFacing:([a-z]+)").upper()
    rows = grid.splitlines()
    if rows[CENTER[0]][CENTER[1]] != {"UP": "↑", "DOWN": "↓", "LEFT": "←", "RIGHT": "→"}[facing]:
        raise ValueError("GlyphBench player marker disagrees with facing")
    inventory = {name: int(read(rf"\b{name.title()}:(\d+)")) for name in ("wood", "stone")}
    inventory["pickaxe"] = GLYPH_TIERS[read(r"^\[Equip\] (\w+) Pickaxe\b").lower()]
    fields = {name: int(read(rf"\b{label}:(\d+)/")) for name, label in zip(
        VITALS, ("HP", "Food", "Drink", "Energy"), strict=True,
    )}
    fields.update({name: read(rf"\b{name.title()}:(yes|no)\b") == "yes" for name in STATUSES})
    return early_view([list(map(glyph, row)) for row in rows], facing, inventory, fields)


def glyphbench_actions(actions: Iterable[str], adapter: CraftaxAdapter) -> list[str]:
    """Resolve source strings through the native named action vocabulary."""
    return [adapter.action_names[adapter.action_id(GLYPH_ACTIONS.get(action, action))] for action in actions]


def public_query(
    observation: JSONObject, task: JSONObject, history: Sequence[JSONObject] = (), *, feedback: str | None = None,
    assigned_intent: JSONObject | None = None,
) -> JSONObject:
    """Use only the current view, assigned goal and already executed primitives."""
    query: JSONObject = {"observation": observation, "task": task, "history": list(history), "allowed_actions": list(ACTIONS)}
    if feedback is not None:
        query["feedback"] = feedback
    if assigned_intent is not None:
        query["assigned_intent"] = assigned_intent
    return query


def action_schema(batch_size: int = 4) -> JSONObject:
    describe_batch_size(batch_size)
    return {
        "type": "object", "properties": {"actions": {
            "type": "array", "items": {"type": "string", "enum": list(ACTIONS)}, "minItems": 1, "maxItems": batch_size,
        }},
        "required": ["actions"], "additionalProperties": False,
    }


def message(role: str, value: JSONObject) -> dict[str, str]:
    return {"role": role, "content": dump(value)}


class CraftaxPrompt:
    """Use the same frozen demonstration turns regardless of the requested model."""

    def __init__(self, system: str, examples: Sequence[Mapping[str, Any]], *, batch_size: int = 4) -> None:
        action_count = describe_batch_size(batch_size)
        self.batch_size = batch_size
        self.prefix = [{"role": "system", "content": (
            system.rstrip() + f"\n\nReturn only a JSON object with an actions array containing {action_count} "
            'from allowed_actions, for example {"actions":["DO"]}.'
        ).lstrip()}]
        self.demo_ids = []
        for example in examples:
            actions = example["answer"]["actions"]
            if not 1 <= len(actions) <= 4 or actions != example["executed_prefix"][:len(actions)]:
                raise ValueError("The ICL answer must be a nonempty prefix of actual execution")
            if any(action not in ACTIONS for action in actions):
                raise ValueError("The ICL answer contains an out-of-scope action")
            self.demo_ids.append(example["id"])
            self.prefix.extend((
                message("user", example["query"]), message("assistant", {"actions": actions[:self.batch_size]}),
            ))

    def render(self, query: Mapping[str, Any]) -> list[dict[str, str]]:
        history = [{"action": row["applied"], "no_op": row["no_op"]} for row in query["history"] if row["executed"]]
        interrupt = query.get("previous_interrupt")
        feedback = INTERRUPTION_FEEDBACK.get(interrupt)
        if interrupt == DirectReason.INVALID_RESPONSE:
            feedback = (f"Invalid action response. Return {describe_batch_size(self.batch_size)} "
                        "from allowed_actions in the JSON actions array.")
        public = public_query(
            query["observation"], query["public_task"], history, feedback=feedback,
            assigned_intent=query.get("assigned_intent"),
        )
        return [*self.prefix, message("user", public)]

    def contract(self, backend: JSONObject, history: int, output_tokens: int, context_limit: int) -> JSONObject:
        contract = {
            "protocol": "craftax-early-direct-v2", "prefix": self.prefix, "demo_ids": self.demo_ids,
            "observation_version": VIEW_VERSION, "schema": action_schema(self.batch_size), "backend": backend,
            "batch_size": self.batch_size,
            "history": history, "output_tokens_per_decision": output_tokens, "context_limit": context_limit,
            "source_sha256": {name.name: file_sha256(name) for name in (
                Path(__file__), Path(local_direct.__file__), Path(native_adapter.__file__),
                Path(api.__file__), Path(experiment_api.__file__), Path(local_models.__file__),
            )},
        }
        return {**contract, "fingerprint": contract_hash(contract)}


class CraftaxICLDomain:
    """Verify ordered milestones and preservation against every native action."""

    rules = ""
    action_names = ACTIONS

    def __init__(
        self, adapter: CraftaxAdapter, snapshot: CraftaxSnapshot, task: CraftaxTask, *, place_table: bool = False,
    ) -> None:
        self.adapter = adapter
        self.snapshot = snapshot
        self.task = task
        self.milestones: list[JSONObject] = []
        self.trace: list[JSONObject] = []
        self.view = adapter.observe(snapshot)
        self.preservation = conjunction(task.goal.preserve, self.view["inventory"])
        self.place_table = place_table
        self.table_placed_at: int | None = None
        self.native_ticks = 0

    def observe(self) -> JSONObject:
        return {**native_view(self.view), "milestones_completed": len(self.milestones),
                "placed_table": self.table_placed_at is not None}

    def check(self) -> tuple[bool | None, bool | None]:
        hits = len(self.milestones) == len(self.task.chain) and conjunction(
            self.task.goal.effects, self.view["inventory"],
        )
        return hits, self.preservation

    def loop_key(self) -> Hashable:
        return self.adapter.loop_key(self.snapshot), len(self.milestones)

    def step(self, action: str) -> DirectStep:
        before = self.view
        outcome = self.adapter.step(self.snapshot, action)
        self.snapshot, self.view = outcome.snapshot, outcome.observation
        facts = self.view["inventory"]
        native_action = self.adapter.action_names[outcome.native_action]
        completed = len(self.milestones)
        self.native_ticks += outcome.native_ticks
        if (native_action == "PLACE_TABLE" and outcome.primitive_action_executed
                and before["inventory"]["wood"] - facts["wood"] == 2
                and before["neighbors"][before["facing"]] != "CRAFTING_TABLE"
                and self.view["neighbors"][before["facing"]] == "CRAFTING_TABLE"
                and (not self.place_table or completed >= 1) and self.table_placed_at is None):
            self.table_placed_at = len(self.trace) + 1
        self.preservation = conjunction(self.task.goal.preserve, facts)
        if completed < len(self.task.chain):
            stage = self.task.chain[completed]
            if self.preservation is True:
                self.preservation = conjunction(stage.preserve, facts)
            if (self.preservation is True and conjunction(stage.effects, before["inventory"]) is False
                    and conjunction(stage.effects, facts) is True
                    and (not self.place_table or completed != 1 or self.table_placed_at is not None)):
                self.milestones.append({
                    "stage": completed + 1, "action": len(self.trace) + 1,
                    "tick": self.native_ticks,
                })
        self.trace.append({
            "requested": action, "applied": native_action, "executed": outcome.primitive_action_executed,
            "ticks": outcome.native_ticks, "state_fingerprint": self.snapshot.fingerprint,
        })
        changed = completed != len(self.milestones) or (
            any(before["inventory"][key] != facts[key] for key in INVENTORY)
            or any(int(before[key]) != int(self.view[key]) for key in (*VITALS, *STATUSES))
        )
        return DirectStep(
            native_action, outcome.primitive_action_executed, outcome.native_ticks, outcome.automatic_ticks,
            outcome.no_op or action == "NOOP", changed, outcome.terminated or outcome.truncated,
        )


def responses_payload(
    route: ModelSettings, messages: Sequence[dict[str, str]], output_tokens: int,
    fingerprint: str, trial_id: str, decision: int, *, batch_size: int = 4,
) -> dict[str, Any]:
    payload = {
        "model": route.model, "input": list(messages), "max_output_tokens": output_tokens, "store": False,
        "metadata": {"component": "policy", "policy_fingerprint": fingerprint, "trial_id": trial_id,
                     "decision": str(decision)},
        "text": {"format": {"type": "json_schema", "name": "craftax_actions", "strict": True,
                            "schema": action_schema(batch_size)}},
    }
    if route.reasoning_effort != "none":
        payload["reasoning"] = {"effort": route.reasoning_effort}
    if route.temperature is not None:
        payload["temperature"] = route.temperature
    return payload


class CraftaxResponsesRole:
    """Route direct policy decisions via the budgeted CaRL Responses cache."""

    def __init__(
        self, api: ExperimentAPI, route: ModelSettings, fingerprint: str, trial_id: str, *, batch_size: int = 4,
    ) -> None:
        describe_batch_size(batch_size)
        self.api, self.route = api, route
        self.fingerprint, self.trial_id = fingerprint, trial_id
        self.batch_size = batch_size
        self.records: list[JSONObject] = []

    def complete_chat(
        self, messages: Sequence[dict[str, str]], *, output_tokens: int, context_limit: int,
        on_payload: Callable[[JSONObject], None] | None = None,
    ) -> tuple[str, int, int]:
        payload = responses_payload(
            self.route, messages, output_tokens, self.fingerprint, self.trial_id, len(self.records) + 1,
            batch_size=self.batch_size,
        )
        record: JSONObject = {"request": payload}
        self.records.append(record)
        if on_payload is not None:
            on_payload(payload)
        response = self.api.call("responses", payload, transport=self.route)
        record.update({key: response.get(key) for key in ("request_hash", "response_id", "model", "status")})
        usage = response.get("usage", {})
        return response["output_text"], usage.get("input_tokens", 0), usage.get("output_tokens", 0)
