"""Public observation, intent grammar and persistent memory for a full-game player."""

import json
import re
from dataclasses import asdict, dataclass

from carl.environment.craftax.luna_full_worker import ACTIONS

GOAL = "Defeat the Necromancer in Craftax Full from an ordinary reset."
OUTPUT_CAP = 512
WINDOW = 2048
SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "maxLength": 120},
        "tool": {"type": "string", "enum": ["work", "wave", "act"]},
        "goal": {"type": "string", "maxLength": 120},
        "actions": {"type": "array", "maxItems": 8, "items": {"type": "string", "enum": list(ACTIONS)}},
        "limit": {"type": "integer"},
        "preserve_hp": {"type": "integer"},
        "memory": {"type": "string", "maxLength": 220},
    },
    "required": ["intent", "tool", "goal", "actions", "limit", "preserve_hp", "memory"],
    "additionalProperties": False,
}
SYSTEM = """Reply with exactly one JSON decision object and no commentary. Play one uninterrupted game of Craftax Full. Win by landing eight hits on the Necromancer on floor 8.
Write your own short intent for each decision. Choose a concrete effect, watch the result and revise the next intent when needed. Keep a short scratchpad of verified progress and what to do next. Your scratchpad replaces the previous one. Carry forward key facts. The worker keeps its own observed map.

Tools
work: assign one semantic goal to the local worker. It selects primitive moves, handles safety and stops at a hit, preserve break, window or handoff. Return actions=[] and 1 <= limit <= 2048. Legal goals:
- floor:N, with N at most the deepest seen floor plus one. For a deeper floor the worker explores, resupplies, builds gear and navigates. The worker may climb for supplies as part of this request. Continue the same target after a partial window, even if back upstairs.
- prepare:4 means stone pickaxe, stone sword, wood >= 4, health >= 8, food/drink/energy >= 6.
- inv:wood:min:8, inv:stone:min:4, inv:torch:min:8, or another inventory minimum. Names are wood, stone, coal, iron, diamond, sapphire, ruby, sapling, torch, arrow.
- equip:pick:min:2 and equip:sword:min:3. Tool tiers 1/2/3/4 are wood/stone/iron/diamond. Armour slot names helmet, chestplate, pants, boots with tiers 1=iron and 2=diamond.
- recover:8 means health >= 8, energy >= 6 and food/drink >= 3. You may combine effects with +.
wave: only on floor 8. Ask the worker to handle combat, recovery and positioning until it hands over an imminent boss strike. Set goal="" and actions=[]. Continue wave if a window ends during preparation. The worker cannot strike the boss.
act: issue 1 to 8 primitive moves yourself, with limit equal to their count. Use goal="" for ordinary direct actions or a measurable effect from the work grammar. On a strike handoff issue exactly ["DO"] with goal="boss:hit". The game confirms the hit and shows the next wave. Always make that strike yourself, including hit eight.

Use preserve_hp=1 in ordinary work. If hurt and close to the bound, give a recovery intent or allow preserve_hp=0 so the worker can escape. A stopped window costs the executed actions. A failed goal or an interruption requires inspecting the new view. A direct batch may stop after a hit, damage, a new nearby threat or floor change.

Only at the initial reset, make one compact readiness request. Once it hits, pick a deeper floor or an unmet objective. After hit or already_met, a goal that holds in the new observation cannot advance the game. Use a long window such as 2048 when pushing a floor boundary. Avoid spending many successive windows on a resource that has not changed. A floor intent is usually the best choice for routine progress. At the boss, clear each wave, let the worker position and recover, and strike on handoff. Health and mana recover safely between waves when supplies permit. Never repeat DO without a fresh handoff or a clearly vulnerable boss directly ahead.

View glyphs include @ player, ? darkness, T tree, # stone, ~ water, + table, F furnace, C chest, >/</x open down/up/locked ladder, M melee, r ranged, ! incoming projectile, B boss. The face and front fields describe the current direction.

Emit the decision JSON exactly once. Keep intent under 120 and memory under 220 characters. Memory contains game facts and the next objective.
"""
BOSS_SYSTEM = """Return exactly one JSON decision. This is the Graveyard. You win after eight confirmed hits.
Read strike_handoff and boss_in_front now. A hit starts a new wave and revokes the previous strike opportunity.
When strike_handoff=true and boss_in_front=true, issue tool="act", goal="boss:hit", actions=["DO"], limit=1.
When there is no strike handoff, issue tool="wave", goal="", actions=[], limit=2048. That asks the worker to clear the next wave, recover and position you. Wait for the fresh handoff before your next DO.
Use preserve_hp=0 in the Graveyard. Write a short new intent and keep the confirmed hit count and next objective in memory. Return the JSON once.
"""


@dataclass(frozen=True)
class Decision:
    intent: str
    tool: str
    goal: str
    actions: list[str]
    limit: int
    preserve_hp: int
    memory: str


def one_object(raw: str) -> dict:
    """Accept one unique schema-shaped decision even if provider text repeats it."""
    decoder = json.JSONDecoder()
    found = []
    offset = 0
    while (start := raw.find("{", offset)) >= 0:
        try:
            data, end = decoder.raw_decode(raw, start)
        except json.JSONDecodeError:
            offset = start + 1
            continue
        offset = end
        if isinstance(data, dict) and set(data) == set(SCHEMA["required"]):
            found.append(data)
    operational = ("tool", "goal", "actions", "limit", "preserve_hp")
    if not found or any(any(data[k] != found[0][k] for k in operational) for data in found[1:]):
        raise ValueError("Expected one unique decision with all seven fields")
    return found[-1]


def parse_decision(raw: str, obs: dict) -> Decision:
    data = one_object(raw)
    candidate = Decision(**data)
    for name, cap in (("intent", 120), ("goal", 120), ("memory", 220)):
        value = getattr(candidate, name)
        if not isinstance(value, str) or len(value) > cap:
            raise ValueError(f"Invalid {name} length")
    if not candidate.intent.strip() or not candidate.goal.isascii():
        raise ValueError("Intent is required and goal must be ASCII")
    if type(candidate.limit) is not int or not 1 <= candidate.limit <= WINDOW:
        raise ValueError("Limit must be between 1 and 2048")
    if type(candidate.preserve_hp) is not int or not 0 <= candidate.preserve_hp <= 5:
        raise ValueError("Preserve_hp must be an integer from 0 through 5")
    if not isinstance(candidate.actions, list) or any(action not in ACTIONS for action in candidate.actions):
        raise ValueError("Unsupported primitive action")
    if candidate.tool == "work":
        if not candidate.goal or candidate.actions or "boss:" in candidate.goal:
            raise ValueError("Work needs one semantic goal and an empty action list")
    elif candidate.tool == "wave":
        if obs["floor"] != 8 or candidate.goal or candidate.actions:
            raise ValueError("Wave is only legal on floor 8 with empty goal and actions")
        if obs.get("strike_handoff") and obs["boss_in_front"]:
            raise ValueError("The worker is already waiting for your direct boss strike")
    elif candidate.tool == "act":
        if not 1 <= len(candidate.actions) <= 8 or candidate.limit != len(candidate.actions):
            raise ValueError("Act needs 1 to 8 primitives and their exact count")
        if candidate.goal == "boss:hit" and (candidate.actions != ["DO"] or not obs["boss_in_front"]):
            raise ValueError("Boss strike requires one DO facing the vulnerable boss")
    else:
        raise ValueError("Unknown tool")
    for atom in candidate.goal.split("+"):
        if atom.startswith("floor:"):
            match = re.fullmatch(r"floor:([0-8])", atom)
            if not match or int(match[1]) > obs["deepest"] + 1:
                raise ValueError("Floor target is beyond the next unexplored floor")
    return candidate


def response_schema(obs: dict) -> dict:
    if obs["floor"] != 8:
        return SCHEMA
    goals = ["", "boss:hit"] if obs["boss_in_front"] else [""]
    return {**SCHEMA, "properties": {**SCHEMA["properties"], "goal": {"type": "string", "enum": goals},
                                    "tool": {"type": "string", "enum": ["act", "wave"]}}}


def messages(obs: dict, memory: str, last: dict | None, bank: list[dict], *, system: str = SYSTEM) -> list[dict]:
    if obs["floor"] == 8:
        ready = obs.get("strike_handoff", last is not None and last["status"] == "strike_handoff")
        stage, selected = ("strike", {"strike"}) if ready else ("settle the current wave", {"wave"})
        system = BOSS_SYSTEM
    elif obs["tick"] == 0:
        stage, selected = "initial readiness", {"ready"}
    elif obs["deepest"] == 0:
        stage, selected = "prepare to descend from the surface", {"window", "floor"}
    else:
        stage, selected = "expedition toward floor 8", {"later"}
    examples = [row["example"] for row in bank if row["kind"] in selected]
    query = {"goal": GOAL, "stage": stage, "observation": obs, "scratchpad": memory, "last": last, "examples": examples}
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(query, ensure_ascii=False, separators=(",", ":"), sort_keys=True)}]


def fixture_choice(obs: dict, last: dict | None) -> str:
    """Local reference for verifying the actuator; never measured as model output."""
    if obs["floor"] == 8:
        if last and last["status"] == "strike_handoff":
            decision = Decision("Strike the vulnerable Necromancer once.", "act", "boss:hit", ["DO"], 1, 0, "Strike checked.")
        else:
            decision = Decision("Handle the current wave and approach a safe strike.", "wave", "", [], WINDOW, 0, "Wait for the handoff.")
    else:
        target = min(8, obs["deepest"] + 1)
        decision = Decision(f"Advance to floor {target}.", "work", f"floor:{target}", [], WINDOW, 0, f"Working toward floor {target}.")
    return json.dumps(asdict(decision))
