"""Publish a small local feed of recorded public frames for the Craftax site."""

import argparse
import json
import os
import re
import tempfile
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from time import sleep

from carl.icl.api import request_cache_digest
from scripts.experiment_support.supervisor.processes import owned_process

PILOT = Path("analysis/icl/offline_pilot/craftax_luna")
CAMPAIGN = PILOT / "campaign_restart"
STUDY = PILOT / "luna_only_20261129"
SITE = STUDY / "session_20261130/scale_repair/site"
CACHE = PILOT / "paid_luna_20261129/cache/openai"
TEMPLATE = Path(__file__).with_name("craftax_luna_live.html")
ID = re.compile(r"[0-9a-f]{64}")
MODEL = "gpt-6-luna"
ACTIVE = {"starting", "running", "verifying"}
MAX_FRAMES = 56
TAIL_BYTES = 1_500_000
TITLES = {"short_ranked_reset": "Full PRI development from reset · short scale",
          "stage_ranked_reset_L24": "Full PRI development from reset · L24 rank bank"}
PUBLIC_METRICS = ("seen", "kills", "boss", "gate", "table", "furnace", "shelter", "wood", "stone", "iron",
                  "pickaxe", "sword", "armour", "torches", "arrows", "health", "food", "drink", "energy", "mana")


def read(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}


def mtime(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return 0


def timestamp(seconds):
    return datetime.fromtimestamp(seconds, UTC).isoformat(timespec="seconds")


@lru_cache(maxsize=384)
def sealed_json(path, _modified):
    return read(path)


def sealed(path):
    return sealed_json(path, mtime(path))


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            f.write(data)
            f.close()
            temporary.chmod(0o644)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def recorded_scoped_process(owner, scope):
    pid = owner.get("pid")
    if not isinstance(pid, int) or pid < 2:
        return False
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    return (scope.encode() in command and
            (b"craftax_luna_admission_wait" in command or b"--live" in command))


def stages_active(receipt):
    return any(s.get("status") == "running" and owned_process(s) for s in receipt.get("stages", []))


def owner_activity(root):
    for receipt_path in (root / "scoped_feedback").glob("*/owner_spawn.json"):
        folder = receipt_path.parent
        receipt = sealed(receipt_path)
        profile = sealed(folder / "profile.json")
        if receipt.get("trial") == profile.get("trial"):
            yield folder, folder, profile, recorded_scoped_process(receipt, folder.name), None
    for pattern in ("*/plan.json", "*/*/plan.json"):
        for path in root.glob(pattern):
            folder = path.parent
            if not (folder / "launches").is_dir():
                continue
            profile = sealed(path).get("profile", {})
            trial = profile.get("trial", "")
            if not ID.fullmatch(trial):
                continue
            bucket = "archived_checkpoints" if profile.get("archive_start") else "runs"
            manifests = sorted(folder.glob("launches/*/supervisor/run_manifest.json"))
            active = bool(manifests and stages_active(read(manifests[-1])))
            yield folder, STUDY / bucket / trial, profile, active, None
    for manifest in (root / "scoped_feedback").glob("*/measurement/launches/*/supervisor/run_manifest.json"):
        receipt = read(manifest)
        if not stages_active(receipt):
            continue
        measure = manifest.parents[3]
        folder = measure.parent
        plan = read(folder / "manifest.json")
        context = next(iter(plan.get("contexts", [])), {})
        profile = {"trial": manifest.as_posix(), "model": MODEL, "seed": context.get("seed"),
                   "method": "directed calibration", "start": "Restored training start"}
        yield folder, measure, profile, True, manifest


def tail(path):
    try:
        with path.open("rb") as f:
            length = f.seek(0, os.SEEK_END)
            offset = max(0, length - TAIL_BYTES)
            f.seek(offset)
            if offset:
                f.readline()
            chunk = f.read(length - f.tell())
    except OSError:
        return
    for line in chunk.split(b"\n")[:-1]:
        try:
            yield json.loads(line)
        except ValueError:
            continue


@lru_cache(maxsize=256)
def decode_observation(digest, receipt_id, trial):
    cached = read(CACHE / f"{digest}.json")
    if cached.get("response_id") != receipt_id or cached.get("request_hash") != digest:
        return None, {}
    request = cached.get("request", {})
    payload = request.get("payload", {})
    metadata = payload.get("metadata", {})
    if (payload.get("model") != MODEL or metadata.get("trial_id") != trial
            or metadata.get("component") not in {"native_generator", "native_policy"}
            or request_cache_digest(request) != digest):
        return None, {}
    try:
        messages = payload["input"]
        visible = json.loads(messages[-1]["content"])["view"]
        crop = visible["crop_9x11"]
        if len(crop) != 9 or any(not isinstance(line, str) or len(line) != 11 for line in crop):
            return None, {}
        prefix = "Primitive keys: "
        keys = next((line.removeprefix(prefix) for line in messages[0]["content"].splitlines() if line.startswith(prefix)), "")
        legend = dict(re.findall(r"(\S)=([A-Z_0-9]+)(?=\s|$)", keys))
        view = {"crop": crop, "tick": visible["tick"], "floor": visible["level"], "position": visible["at"],
                "face": visible.get("face"), "hud": visible.get("hud", {}), "inventory": visible.get("stock_nonzero", {}),
                "visible_entities": visible.get("nearby_entities", []), "items": visible.get("items", []),
                "gate_open": visible.get("gate_open"), "progress": metrics(visible.get("progress", {}))}
        return view, legend
    except (KeyError, TypeError, ValueError, IndexError):
        return None, {}


def observation(row, trial):
    response = row.get("response") or {}
    digest, receipt_id = response.get("request_sha256"), response.get("response_id")
    if not isinstance(digest, str) or not ID.fullmatch(digest) or not isinstance(receipt_id, str):
        return None, {}
    if not (CACHE / f"{digest}.json").is_file():
        return None, {}
    return decode_observation(digest, receipt_id, trial)


def intents(row):
    if row["type"] == "generation":
        candidates = row.get("intents", [])
    else:
        candidates = [row.get("intent") or {}]
    return [h for h in candidates if isinstance(h.get("instruction"), str)]


def metrics(values):
    return {key: values[key] for key in PUBLIC_METRICS
            if key in values and isinstance(values[key], (int, float, bool))}


def predicates(h, key):
    return [{"field": row["field"], "value": row["value"]} for row in h.get(key, [])
            if row.get("field") in {*PUBLIC_METRICS, "floor", "at", "spells", "enchanted_sword", "enclosed"}
            and isinstance(row.get("value"), (int, float, bool))]


def native_actions(codes, legend):
    if not isinstance(codes, (str, list)):
        return []
    return [legend.get(code, code) for code in codes if isinstance(code, str)]


def frames(path, trial):
    parts = {"search": [], "live": []}
    priority = depth = queued = None
    for row in tail(path):
        phase = row.get("phase")
        if phase not in parts or not isinstance(row.get("index"), int):
            continue
        kind = row.get("type")
        if kind == "queue_pop":
            priority, depth, queued = (row.get(k) for k in ("priority", "depth", "queue_remaining"))
        if kind not in {"queue_pop", "generation", "independent_intent", "action", "forced_ticks"}:
            continue
        parts[phase].append((row, (priority, depth, queued) if phase == "search" else (None, None, None)))
    for phase, entries in parts.items():
        records = []
        prior_view = None
        for row, (rank, level, queue_remaining) in entries[-MAX_FRAMES:]:
            kind = row["type"]
            visible, legend = observation(row, trial)
            if visible is not None:
                prior_view = visible, row.get("before")
            elif prior_view is not None and prior_view[1] == (row.get("before") or row.get("start")):
                visible = prior_view[0]
            recorded = row.get("step_log") or []
            applied = [step for step in recorded if step.get("executed")]
            last = next((step for step in reversed(recorded) if step.get("executed") or step.get("native_ticks")), None)
            after = ({"tick": last["tick"], "floor": last["floor"], "position": last["position"],
                      "health": last["vitals"]["health"],
                      "metrics": metrics((row.get("measured_after") or {}) | last["vitals"])} if last else None)
            feedback = row.get("feedback", {})
            all_intents = intents(row)
            assigned = all_intents[0] if all_intents else {}
            records.append({"index": row["index"], "phase": phase, "type": kind, "priority": rank, "depth": level,
                            "queue_remaining": queue_remaining, "view": visible, "after": after,
                            "intent": assigned.get("instruction"), "effects": predicates(assigned, "effects"),
                            "preserve": predicates(assigned, "preserve"),
                            "options": [h["instruction"] for h in all_intents] if kind == "generation" else [],
                            "requested": native_actions(row.get("requested"), legend),
                            "executed": [step["applied"] for step in applied],
                            "discarded_count": len(feedback.get("discarded") or ""),
                            "no_ops": feedback.get("no_ops", 0), "stop": feedback.get("stop"),
                            "world_ticks": sum(step.get("native_ticks", 0) for step in recorded),
                            "automatic_ticks": sum(step.get("automatic_ticks", 0) for step in recorded),
                            "new_achievements": sorted({a for step in recorded for a in step.get("new_achievements", [])})})
        parts[phase] = records
    return parts


def reset_lineage(root):
    candidates = [p for p in (root / "actual_surface_lineage").glob("through_tick_*.json")
                  if p.stem.rsplit("_", 1)[-1].isdigit()]
    if not candidates:
        return None, set(), None
    latest = max(candidates, key=lambda p: int(p.stem.rsplit("_", 1)[-1]))
    proof = sealed(latest)
    chain = proof.get("actual_chain", [])
    if not chain or proof.get("new_model_requests"):
        return None, set(), None
    return proof.get("seed"), {row["name"] for row in chain}, chain[-1]["end"]


def feed_row(item, root, lineage, *, include_frames):
    scope, folder, profile, active, calibration = item
    trace = folder / "trace.jsonl"
    latest = max(mtime(path) for path in (trace, folder / "progress.json", folder / "result.json",
                                        folder / "verification.json", scope / "owner_spawn.json", calibration or folder))
    result, proof, progress = (read(folder / name) for name in ("result.json", "verification.json", "progress.json"))
    if proof:
        status = "verified"
    elif result:
        status = "verifying" if active else "finished"
    elif active:
        status = "running" if trace.is_file() or calibration else "starting"
    else:
        status = "interrupted"
    title = TITLES.get(scope.name, scope.name.replace("_", " ").capitalize())
    state = result or progress
    counts, ledger = state.get("counts") or {}, state.get("ledger") or {}
    start = profile.get("start") or "Native scoped run"
    origin = "calibration" if calibration else ("ordinary_reset" if "ordinary unmodified" in start else "restored")
    seed, lineage_members, endpoint = lineage
    if origin == "restored" and profile.get("seed") == seed and (
        scope.name in lineage_members
        or endpoint is not None and sealed(scope / "manifest.json").get("start") == endpoint
    ):
        origin = "ordinary_reset_continuation"
    return {"id": scope.relative_to(root).as_posix() if calibration else profile["trial"], "name": title,
            "model": profile["model"], "method": profile.get("method"), "seed": profile.get("seed"),
            "status": status, "scope": start, "origin": origin, "updated_at": timestamp(latest),
            "outcome": result.get("status"), "cost_usd": ledger.get("settled_usd"),
            "counters": {"pops": counts.get("full_queue_pops", 0), "search_controls": counts.get("search_primitives", 0),
                         "live_controls": counts.get("live_primitives", 0), "requests": ledger.get("physical_calls", 0)},
            "branches": frames(trace, profile["trial"]) if include_frames else {"search": [], "live": []}}


def publish(root, site, *, recent=8):
    folder = site / "craftax-live"
    html = TEMPLATE.read_bytes()
    index = folder / "index.html"
    if not index.is_file() or index.read_bytes() != html:
        write_atomic(index, html)
    eligible = [item for item in owner_activity(root) if item[2].get("model") == MODEL and item[2].get("trial")]
    lineage = reset_lineage(root)
    summaries = [(feed_row(item, root, lineage, include_frames=False), item) for item in eligible]
    active = [pair for pair in summaries if pair[0]["status"] in ACTIVE]
    finished = [pair for pair in summaries if pair[0]["status"] not in ACTIVE]
    recent_pairs = sorted(finished, key=lambda pair: pair[0]["updated_at"], reverse=True)[:recent]
    selected = sorted(active, key=lambda pair: (not pair[0]["origin"].startswith("ordinary_reset"), pair[0]["name"])) + recent_pairs
    seen = set()
    runs = []
    for summary, item in selected:
        if summary["id"] not in seen:
            seen.add(summary["id"])
            runs.append(feed_row(item, root, lineage, include_frames=True))
    payload = {"updated_at": datetime.now(UTC).isoformat(timespec="seconds"), "runs": runs}
    write_atomic(folder / "feed.json", (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    return len(active), len(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=SITE)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if os.environ.get("CARL_CAMPAIGN_MAX_USD") != "0":
        parser.error("Use zero model budget for the local live viewer")
    previous = None
    while True:
        counts = publish(CAMPAIGN, args.site)
        if counts != previous:
            print(json.dumps({"active": counts[0], "displayed": counts[1], "new_model_requests": 0}), flush=True)
            previous = counts
        if not args.watch:
            break
        sleep(3)


if __name__ == "__main__":
    main()
