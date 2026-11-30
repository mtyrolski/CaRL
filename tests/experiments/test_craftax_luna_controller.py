"""Exercise the Craftax controller interface without model inference."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from carl.environment.craftax import CraftaxAdapter
from carl.icl.config import ROOT
from carl.icl.planning.craftax_icl import ACTIONS, CraftaxICLDomain, CraftaxPrompt, action_schema
from carl.icl.planning.local_direct import DirectLimits, parse_batch
from scripts import run_craftax_controller as runner


class ScriptedRole:
    def __init__(self, replies: list[str]) -> None:
        self.replies = iter(replies)
        self.queries: list[dict[str, Any]] = []

    def complete_chat(self, messages: Sequence[dict[str, str]], **_options: object) -> tuple[str, int, int]:
        self.queries.append(json.loads(messages[-1]["content"]))
        return next(self.replies), 10, 5


def native_case(name: str) -> tuple[runner.Case, CraftaxAdapter]:
    pytest.importorskip("craftax", reason="The real Craftax backend is optional")
    case = next(case for case in runner.read_cases() if case.id == name)
    return case, CraftaxAdapter(map_size=case.map_size, max_steps=case.cap)


@pytest.fixture(scope="module")
def prepared_chain() -> tuple[runner.Case, CraftaxAdapter]:
    return native_case("wood-to-stone-pickaxe-prepared")


def play(
    case: runner.Case, domain: CraftaxICLDomain, role: ScriptedRole, limits: DirectLimits,
) -> dict[str, Any]:
    prompt = runner.load_prompt(0, batch_size=limits.batch_size)
    policy = runner.policy_contract(prompt, {"model": "scripted-test"}, limits)
    trial_id = runner.trial_identity(case, domain, policy, limits, 0)
    return runner.episode(role, domain, case, prompt, limits, policy, trial_id, controller="scripted-test", mode="test")


@pytest.mark.parametrize(("batch_size", "description"), [(1, "exactly one action"), (4, "one to four actions")])
def test_prompt_demonstration_schema_and_parser_use_same_width(batch_size: int, description: str) -> None:
    actions = ["RIGHT", "DO"]
    prompt = CraftaxPrompt("Play Craftax.", [{
        "id": "test-prefix", "query": {}, "answer": {"actions": actions}, "executed_prefix": actions,
    }], batch_size=batch_size)
    assert description in prompt.prefix[0]["content"]
    assert json.loads(prompt.prefix[2]["content"]) == {"actions": actions[:batch_size]}
    assert actions == ["RIGHT", "DO"]
    schema = action_schema(batch_size)
    assert schema["properties"]["actions"] == {
        "type": "array", "items": {"type": "string", "enum": list(ACTIONS)}, "minItems": 1, "maxItems": batch_size,
    }
    for width in range(6):
        reply = json.dumps({"actions": ["DO"] * width})
        if 1 <= width <= batch_size:
            assert parse_batch(reply, ACTIONS, batch_size=batch_size, strict=True) == (["DO"] * width, None)
        else:
            with pytest.raises(ValueError, match=description):
                parse_batch(reply, ACTIONS, batch_size=batch_size, strict=True)


@pytest.mark.parametrize("bad_reply", [
    '{"actions":["DO"],"intent":"extra key"}', '{"actions":[{"name":"DO"}]}', '{"actions":["do"]}',
    '{"actions":["ATTACK"]}', '{"actions":["DO"]} trailing text',
])
def test_craftax_parser_checks_the_public_action_format(bad_reply: str) -> None:
    with pytest.raises(ValueError):
        parse_batch(bad_reply, ACTIONS, strict=True)


def test_regular_cli_preview_binds_batch_size_to_payload(
    prepared_chain: tuple[runner.Case, CraftaxAdapter], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(runner, "RUNS", tmp_path)
    case, _ = prepared_chain
    previews = []
    for width in (1, 4):
        args = runner.parser().parse_args([
            "--mode", "preview", "--target", "luna", "--shots", "0", "--case", case.id, "--batch-size", str(width),
        ])
        assert runner.run(args) == 0
        path = tmp_path / f"batch-{width}" / "preview/gpt-6-luna/0-shot" / f"{case.id}.json"
        preview = json.loads(path.read_text())
        assert preview["limits"]["batch_size"] == preview["policy"]["batch_size"] == width
        assert preview["payload"]["text"]["format"]["schema"] == preview["policy"]["schema"] == action_schema(width)
        assert preview["model_api_calls"] == 0
        assert json.loads(preview["payload"]["input"][-1]["content"]) == preview["initial_query"]
        previews.append(preview)
    assert previews[0]["initial_query"] == previews[1]["initial_query"]
    for field in ("trial_id", "canonical_request_digest"):
        assert previews[0][field] != previews[1][field]
    assert previews[0]["policy"]["fingerprint"] != previews[1]["policy"]["fingerprint"]


def test_recorded_zero_wood_reset_replays_no_op_and_loop() -> None:
    case, adapter = native_case("wood-to-stone-pickaxe-reset-646828667")
    batch = ["PLACE_TABLE", "MAKE_WOOD_PICKAXE", "MAKE_STONE_PICKAXE", "NOOP"]
    role = ScriptedRole([json.dumps({"actions": batch})] * 10)
    artifact = play(case, case.domain(adapter), role, DirectLimits(decisions=48, primitive_actions=48, native_ticks=48))
    result = artifact["result"]
    assert artifact["initial_snapshot"]["fingerprint"] == "bb91e51fb81de971f934fe455e7c91951f69036486a807c3edaafaafdeca36c4"
    assert artifact["final_snapshot"]["fingerprint"] == "729e6f3899632c26588fac156228e33549034b26448945130b2e4985cca2423f"
    first = result["decisions"][0]
    assert first["actions"] == batch
    assert first["query"]["observation"]["inventory"]["wood"] == first["obs_after"]["inventory"]["wood"] == 0
    assert first["query"]["observation"]["tiles"][3][5] == "."
    assert first["interrupt"] == "no_op" and first["executed_prefix"] == ["PLACE_TABLE"]
    assert first["discarded_suffix"] == batch[1:] and first["executed_no_ops"] == first["native_ticks"] == 1
    assert role.queries[1]["history"] == [{"action": "PLACE_TABLE", "no_op": True}]
    assert role.queries[1]["observation"] == first["obs_after"]
    assert "had no effect" in role.queries[1]["feedback"]
    assert result["stop"] == "loop_limit" and len(role.queries) == 10
    assert [
        d for d, decision in enumerate(result["decisions"], 1) if decision["steps"][0]["revisited_state"]
    ] == [8, 10]
    assert "returned to an earlier state" in role.queries[8]["feedback"]
    assert result["executed_primitives"] == result["native_ticks"] == 10
    assert result["executed_no_ops"] == 8
    assert result["requested_primitives"] == 40 and result["discarded_primitives"] == 30


@pytest.mark.parametrize("batch_size", [1, 4])
def test_invalid_json_and_oversized_batch_spend_no_primitives(
    prepared_chain: tuple[runner.Case, CraftaxAdapter], batch_size: int,
) -> None:
    case, adapter = prepared_chain
    oversize = json.dumps({"actions": ["DO"] * (batch_size + 1)})
    role = ScriptedRole(["malformed reply", oversize, '{"actions":["DO"]}'])
    artifact = play(case, case.domain(adapter), role, DirectLimits(batch_size=batch_size))
    result = artifact["result"]
    assert result["errors"] == 2 and result["requested_primitives"] == result["native_ticks"] == 1
    for bad, following in zip(result["decisions"][:2], role.queries[1:], strict=True):
        assert bad["interrupt"] == "invalid_response" and bad["steps"] == []
        assert bad["actions"] == bad["executed_prefix"] == bad["discarded_suffix"] == []
        assert bad["native_ticks"] == bad["executed_no_ops"] == 0
        assert following["history"] == []
        assert following["observation"] == bad["obs_after"] == artifact["initial_view"]
        assert "Invalid action response" in following["feedback"]
        assert "malformed reply" not in following["feedback"]
    assert result["input_tokens"] == 30


def test_progress_interrupt_refreshes_observation_and_omits_discarded_actions(
    prepared_chain: tuple[runner.Case, CraftaxAdapter],
) -> None:
    case, adapter = prepared_chain
    role = ScriptedRole(['{"actions":["DO","NOOP","LEFT","RIGHT"]}', '{"actions":["MAKE_WOOD_PICKAXE"]}'])
    artifact = play(case, case.domain(adapter), role, DirectLimits(decisions=2))
    result = artifact["result"]
    first, second = result["decisions"]
    assert first["interrupt"] == "changed_task_observation"
    assert first["executed_prefix"] == ["DO"] and first["discarded_suffix"] == ["NOOP", "LEFT", "RIGHT"]
    assert role.queries[1]["history"] == [{"action": "DO", "no_op": False}]
    assert role.queries[1]["observation"] == first["obs_after"] == first["observation_after_interrupt"]
    assert first["obs_after"]["inventory"]["wood"] == first["query"]["observation"]["inventory"]["wood"] + 1
    assert "task observation changed" in role.queries[1]["feedback"]
    assert second["obs_after"] == artifact["final_view"]
    assert result["executed_primitives"] == result["native_ticks"] == 2
    assert result["requested_primitives"] == 5 and result["discarded_primitives"] == 3
    assert result["unexecuted_primitives"] == result["executed_no_ops"] == result["automatic_ticks"] == 0


def test_blocked_move_turns_without_rotating_the_view() -> None:
    case, adapter = native_case("collect-wood-prepared")
    start = adapter.stage(
        adapter.reset(case.task.seed), facing="UP", tiles={"UP": "STONE", "RIGHT": "TREE", "LEFT": "WATER"},
    )
    domain = CraftaxICLDomain(adapter, start, case.task)
    role = ScriptedRole(['{"actions":["RIGHT"]}', '{"actions":["DO"]}'])
    artifact = play(case, domain, role, DirectLimits(decisions=2, batch_size=1, wall_seconds=600))
    assert len(role.queries) == 2, artifact["result"]["stop"]
    start_view, turned = (query["observation"] for query in role.queries)
    assert start_view["facing"] == "UP" and turned["facing"] == "RIGHT"
    for view in (start_view, turned):
        assert view["tiles"][4][5] == "@"
        assert view["tiles"][3][5] == "s" and view["tiles"][4][6] == "t" and view["tiles"][4][4] == "~"
    assert adapter.loop_key(start)[1] == adapter.loop_key(domain.snapshot)[1]
    assert role.queries[1]["history"] == [{"action": "RIGHT", "no_op": False}]
    assert artifact["result"]["success"] and artifact["final_view"]["inventory"]["wood"] == 1
