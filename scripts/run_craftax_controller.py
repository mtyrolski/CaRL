"""Preview or run a frozen Craftax ICL controller from the CaRL checkout."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from carl.environment.craftax import CraftaxAdapter
from carl.environment.craftax.adapter import CRAFTAX_VERSION
from carl.icl.api import request_cache_digest, write_json
from carl.icl.campaign_budget import CampaignLedger
from carl.icl.config import Limits, ModelSettings
from carl.icl.experiment import credentials
from carl.icl.experiment_api import ExperimentAPI
from carl.icl.intents.generation.data import file_sha256
from carl.icl.planning import craftax_recipe
from carl.icl.planning.craftax_icl import (
    CraftaxICLDomain, CraftaxPrompt, CraftaxResponsesRole, public_query, responses_payload,
)
from carl.icl.planning.craftax_tasks import CraftaxScenario, CraftaxTask, InventoryThreshold, load_tasks
from carl.icl.planning.local_direct import (
    ACTION_BATCH_SIZES, DirectDomain, DirectLimits, DirectRole, load_direct_controller, run_direct,
)
from carl.icl.policy_relative.labels import contract_hash

CONFIG = Path("configs/icl/craftax/controller")
STUDY = Path("analysis/icl/offline_pilot/craftax_controller")
RUNS = STUDY.parent / "craftax_luna/interface/runs"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Case:
    id: str
    start: str
    map_size: int
    cap: int
    task: CraftaxTask
    instruction: str

    def domain(self, adapter: CraftaxAdapter) -> CraftaxICLDomain:
        snapshot = adapter.reset(self.task.seed)
        if self.start == "prepared":
            snapshot = adapter.stage(snapshot, **self.task.scenario.model_dump())
        return CraftaxICLDomain(adapter, snapshot, self.task, place_table=self.start == "reset")

    def public_task(self) -> dict:
        goal = self.task.goal.model_dump(mode="json")
        return {
            "instruction": self.instruction, "effects": goal["effects"], "preserve": goal["preserve"],
            "milestones": [stage.model_dump(mode="json")["effects"] for stage in self.task.chain],
            "place_table": self.start == "reset",
        }

    def identity(self) -> dict:
        return {
            "id": self.id, "start": self.start, "environment": f"Craftax-{CRAFTAX_VERSION}-CPU",
            "map_size": self.map_size, "cap": self.cap, "task": self.task.model_dump(mode="json"),
            "instruction": self.instruction,
        }


def read_cases(path: Path = CONFIG / "tasks.json") -> list[Case]:
    config = read_json(path)
    base = load_tasks(Path(config["base_manifest"]))
    cases = []
    for entry in config["cases"]:
        task = base.by_id(entry["base_task"])
        if entry["start"] == "prepared":
            cases.append(Case(entry["id"], entry["start"], entry["map_size"], entry["cap"], task, entry["instruction"]))
            continue
        if entry["start"] != "reset":
            raise ValueError(f"Unknown Craftax start: {entry['start']}")
        wood = InventoryThreshold(item="wood", count=entry["wood_milestone"])
        chain = (task.chain[0].model_copy(update={"effects": (wood,)}), *task.chain[1:])
        for seed in entry["seeds"]:
            case_id = f"{entry['id']}-{seed}"
            reset_task = task.model_copy(update={
                "task_id": case_id, "seed": seed, "scenario": CraftaxScenario(), "chain": chain,
                "goal": task.goal.model_copy(update={"preserve": ()}),
            })
            cases.append(Case(case_id, entry["start"], entry["map_size"], entry["cap"], reset_task, entry["instruction"]))
    return cases


def load_prompt(shots: int, bank: Path = STUDY / "icl_bank.json", *, batch_size: int = 4) -> CraftaxPrompt:
    examples = read_json(bank)["examples"] if shots else []
    if len(examples) != shots:
        raise ValueError(f"Expected {shots} frozen demonstrations")
    return CraftaxPrompt((CONFIG / "system.txt").read_text(encoding="utf-8"), examples, batch_size=batch_size)


def direct_limits(case: Case, models: dict, *, batch_size: int = 4) -> DirectLimits:
    return DirectLimits(
        decisions=case.cap, primitive_actions=case.cap, native_ticks=case.cap, history=models["history"],
        output_tokens=models["max_output_tokens_per_decision"], context_limit=models["context_limit"],
        wall_seconds=models["limits"]["wall_seconds"], batch_size=batch_size,
    )


def provider_limits(case: Case, models: dict) -> Limits:
    return Limits(max_requests=case.cap, **models["limits"])


def policy_contract(prompt: CraftaxPrompt, backend: dict, limits: DirectLimits) -> dict:
    if prompt.batch_size != limits.batch_size:
        raise ValueError("The prompt and runner must use the same batch size")
    return prompt.contract(backend, limits.history, limits.output_tokens, limits.context_limit)


def provider_role(
    cache: Path, mode: str, route: ModelSettings, limits: Limits, policy: dict, trial_id: str,
    *, ledger: CampaignLedger | None = None, client: Any = None, client_factory: Any = None,
) -> CraftaxResponsesRole:
    api = ExperimentAPI(
        cache, mode, limits, transport=route, ledger=ledger, client=client, client_factory=client_factory,
    )
    return CraftaxResponsesRole(api, route, policy["fingerprint"], trial_id, batch_size=policy["batch_size"])


def trial_identity(case: Case, domain: CraftaxICLDomain, policy: dict, limits: DirectLimits, replicate: int) -> str:
    return contract_hash({
        "case": case.identity(), "starting_snapshot": domain.snapshot.fingerprint,
        "policy_fingerprint": policy["fingerprint"], "limits": asdict(limits), "replicate": replicate,
    })


def episode(
    role: DirectRole, domain: CraftaxICLDomain, case: Case, prompt: CraftaxPrompt, limits: DirectLimits,
    policy: dict, trial_id: str, *, controller: str | None, mode: str,
) -> dict:
    initial = domain.adapter.snapshot_record(domain.snapshot)
    initial_view = domain.observe()
    result = run_direct(
        role, cast(DirectDomain, domain), case.public_task(), limits, render_messages=prompt.render, strict_actions=True,
    )
    final_view = domain.observe()
    decisions = result["decisions"]
    for index, decision in enumerate(decisions):
        steps = decision["steps"]
        decision.setdefault("actions", [])
        decision.setdefault("discarded_suffix", [])
        decision["executed_prefix"] = [step["applied"] for step in steps if step["executed"]]
        decision["unexecuted_actions"] = [step["action"] for step in steps if not step["executed"]]
        decision["executed_no_ops"] = sum(step["no_op"] and step["executed"] for step in steps)
        decision["native_ticks"] = sum(step["native_ticks"] for step in steps)
        decision["automatic_ticks"] = sum(step["automatic_ticks"] for step in steps)
        decision["obs_after"] = decisions[index + 1]["query"]["observation"] if index + 1 < len(decisions) else final_view
    result["discarded_primitives"] = sum(len(decision["discarded_suffix"]) for decision in decisions)
    result["unexecuted_primitives"] = sum(len(decision["unexecuted_actions"]) for decision in decisions)
    return {
        "controller": controller, "mode": mode, "policy": policy, "trial_id": trial_id,
        "case": case.identity(), "limits": asdict(limits), "initial_snapshot": initial, "initial_view": initial_view,
        "final_snapshot": domain.adapter.snapshot_record(domain.snapshot), "final_view": final_view,
        "milestones": domain.milestones, "table_placed_at": domain.table_placed_at, "native_trace": domain.trace,
        "result": result,
    }


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("preview", "recipe", "local", "replay", "execute"), default="preview")
    cli.add_argument("--target", choices=("terra", "luna", "all"), default="all")
    cli.add_argument("--shots", choices=("0", "4", "both"), default="both")
    cli.add_argument("--batch-size", type=int, choices=ACTION_BATCH_SIZES, default=4,
                     help="Maximum actions per decision. Use 1 for single-action control.")
    cli.add_argument("--case", default="all", help="Case ID, including seed suffix for a specific natural reset")
    cli.add_argument("--cases", type=Path, default=CONFIG / "tasks.json")
    cli.add_argument("--bank", type=Path, default=STUDY / "icl_bank.json")
    cli.add_argument("--models", type=Path, default=CONFIG / "models.json")
    cli.add_argument("--local-controller", type=Path)
    cli.add_argument("--campaign-budget", type=Path, help="Existing CaRL campaign ledger configuration")
    cli.add_argument("--cache", type=Path, help="Explicit provider cache root for execute/replay")
    cli.add_argument("--replicate", type=int, default=0)
    cli.add_argument("--output", type=Path, help="Output folder. Defaults to the isolated run folder for this batch size.")
    return cli


def run(args: argparse.Namespace) -> int:
    cases = [case for case in read_cases(args.cases) if args.case in ("all", case.id)]
    if not cases or args.replicate < 0:
        raise ValueError("Provide a valid case and a nonnegative replicate")
    models = read_json(args.models)
    variants = (0,) if args.mode == "recipe" else (0, 4) if args.shots == "both" else (int(args.shots),)
    prompts = {shot: load_prompt(shot, args.bank, batch_size=args.batch_size) for shot in variants}
    output_root = args.output if args.output is not None else RUNS / f"batch-{args.batch_size}"
    if args.mode in ("replay", "execute") and args.cache is None:
        raise ValueError("Supply --cache for provider execution or replay")
    ledger = CampaignLedger(args.campaign_budget) if args.campaign_budget and args.mode in ("replay", "execute") else None
    if args.mode == "local":
        if args.local_controller is None:
            raise ValueError("Supply --local-controller with a pinned local base snapshot")
        local, backend = load_direct_controller(args.local_controller)
        roles = [(backend["model_id"], {**backend, "binding_seconds": None}, local, None)]
    elif args.mode == "recipe":
        recipe = craftax_recipe.VisibleRecipeRole()
        roles = [(craftax_recipe.MODEL_ID, {
            "model": craftax_recipe.MODEL_ID, "source_sha256": file_sha256(Path(craftax_recipe.__file__)),
        }, recipe, None)]
    else:
        if args.mode == "execute":
            credentials("openai")
        roles = []
        for target, definition in models["routes"].items():
            if args.target in ("all", target):
                route = ModelSettings.model_validate(definition)
                roles.append((route.model, route.identity(), None, route))
    adapters = {}
    for case in cases:
        key = (case.map_size, case.cap)
        if key not in adapters:
            adapters[key] = CraftaxAdapter(max_steps=case.cap, map_size=case.map_size)
        adapter = adapters[key]
        limits = direct_limits(case, models, batch_size=args.batch_size)
        for name, backend, role, route in roles:
            for shot, prompt in prompts.items():
                domain = case.domain(adapter)
                policy = policy_contract(prompt, backend, limits)
                trial_id = trial_identity(case, domain, policy, limits, args.replicate)
                if args.mode == "preview":
                    assert route is not None
                    messages = prompt.render({
                        "observation": domain.observe(), "public_task": case.public_task(), "history": [],
                    })
                    payload = responses_payload(
                        route, messages, limits.output_tokens, policy["fingerprint"], trial_id, 1,
                        batch_size=limits.batch_size,
                    )
                    artifact = {
                        "mode": "preview", "status": "planned", "controller": None, "requested_model": name,
                        "case": case.identity(), "policy": policy, "trial_id": trial_id, "payload": payload,
                        "initial_query": public_query(domain.observe(), case.public_task()),
                        "canonical_request_digest": request_cache_digest({"endpoint": "responses", "payload": payload}),
                        "limits": asdict(limits), "provider_limits": provider_limits(case, models).model_dump(mode="json"),
                        "model_api_calls": 0,
                    }
                    output = output_root / "preview" / name / f"{shot}-shot" / f"{case.id}.json"
                else:
                    active_role: DirectRole | None = role
                    routed = None
                    if route is not None:
                        routed = provider_role(
                            args.cache, "openai" if args.mode == "execute" else "replay", route,
                            provider_limits(case, models), policy, trial_id, ledger=ledger,
                        )
                        active_role = routed
                    assert active_role is not None
                    controller = None if args.mode == "replay" else name
                    artifact = episode(active_role, domain, case, prompt, limits, policy, trial_id,
                                       controller=controller, mode=args.mode)
                    artifact["model_api_calls"] = 0
                    if routed is not None:
                        api = routed.api
                        artifact.update(
                            requested_model=name, requests=routed.records, api=api.metrics,
                            provider_limits=api.limits.model_dump(mode="json"),
                            model_api_calls=api.metrics["physical_requests"],
                        )
                    root = (output_root / "replay" / name if args.mode == "replay" else
                            output_root / "results" / name / args.mode)
                    output = root / f"{shot}-shot" / f"{case.id}-r{args.replicate}.json"
                write_json(output, artifact)
                print(output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run(parser().parse_args()))
