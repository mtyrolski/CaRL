"""A deterministic recipe controller using the same public view as Craftax ICL."""

import json
from collections import deque
from collections.abc import Callable, Sequence

from carl.icl.planning.craftax_icl import CENTER, DIRECTIONS, dump
from carl.icl.types import JSONObject

MODEL_ID = "craftax-visible-recipe-v1"
Pose = tuple[int, int, str]


def choose_action(query: dict) -> str:
    observation, task = query["observation"], query["task"]
    rows = observation["tiles"]
    wood, stone, tier = (observation["inventory"][name] for name in ("wood", "stone", "pickaxe"))
    wood_reserve = max((p["count"] for p in task["preserve"] if p.get("item") == "wood"), default=0)

    def tile(row: int, col: int) -> str:
        if 0 <= row < len(rows) and 0 <= col < len(rows[0]):
            return rows[row][col]
        return "?"

    def faced(pose: Pose) -> str:
        row, col, facing = pose
        dr, dc = DIRECTIONS[facing]
        return tile(row + dr, col + dc)

    def route(ready: Callable[[Pose], bool], action: str) -> str | None:
        start = (*CENTER, observation["facing"])
        queue: deque[tuple[Pose, str | None]] = deque([(start, None)])
        seen: set[Pose] = {start}
        while queue:
            pose, first = queue.popleft()
            if ready(pose):
                return first or action
            row, col, _ = pose
            for direction, (dr, dc) in DIRECTIONS.items():
                r, c = row + dr, col + dc
                if tile(r, c) not in ".@":
                    r, c = row, col
                next_pose = (r, c, direction)
                if next_pose not in seen:
                    seen.add(next_pose)
                    queue.append((next_pose, first or direction))
        return None

    def gather(material: str) -> str | None:
        return route(lambda pose: faced(pose) == material, "DO")

    def a_table(pose: Pose) -> bool:
        row, col, _ = pose
        return any(tile(row + dr, col + dc) == "c" for dr in (-1, 0, 1) for dc in (-1, 0, 1))

    complete = observation["milestones_completed"]
    effects = task["milestones"][complete] if complete < len(task["milestones"]) else task["effects"]
    for effect in effects:
        item = effect.get("item")
        if item == "wood" and wood < effect["count"]:
            return gather("t") or "NOOP"
        if item == "stone" and stone < effect["count"] and tier >= 1:
            return gather("s") or "NOOP"
        if effect.get("tool") == "pickaxe" and tier < effect["tier"]:
            if effect["tier"] == 2 and stone < 1 and tier >= 1:
                return gather("s") or "NOOP"
            craft = "MAKE_WOOD_PICKAXE" if effect["tier"] == 1 else "MAKE_STONE_PICKAXE"
            must_place = task["place_table"] and not observation["placed_table"]
            station = route(a_table, craft) if not must_place else None
            if station is not None:
                return (gather("t") or "NOOP") if wood <= wood_reserve else station
            if wood >= wood_reserve + 3:
                return route(lambda pose: faced(pose) in ".@", "PLACE_TABLE") or "NOOP"
            return gather("t") or "NOOP"
    return "NOOP"


class VisibleRecipeRole:
    """Emit the normal action JSON without a model or transport."""

    def complete_chat(
        self, messages: Sequence[dict[str, str]], *, output_tokens: int, context_limit: int,
        on_payload: Callable[[JSONObject], None] | None = None,
    ) -> tuple[str, int, int]:
        return dump({"actions": [choose_action(json.loads(messages[-1]["content"]))]}), 0, 0
