"""Build dense, provenance-tagged trajectory records from local CaRL evidence."""

import argparse
import gzip
import json
import os
import re
import sqlite3
import zlib
from zipfile import ZipFile
from collections import Counter
from functools import lru_cache
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from carl.icl.boards import SYMBOLS, canonical_layout_id, from_rows, state_hash, tiles
from carl.icl.data_sources.sokoban import verify_solution
from carl.icl.intent_domain import SokobanSnapshot, replay_fragment

PILOT = Path("analysis/icl/offline_pilot")
LUNA = PILOT / "craftax_luna"
ASTRA = PILOT / "astra_craftax"
INDEX = Path("analysis/sokoban-hindsight/corpus/private/trace_index.sqlite3")
OUT = Path("analysis/icl/trajectory_embeddings/corpus")
ASSETS = Path("carl/environment/sokoban/surface/16x16pixels")
ASSET_NAMES = ("wall", "floor", "box_target", "box_on_target", "box", "player", "player_on_target")
ASTRA_LOG = ASTRA / "craftax_win_decisions.jsonl.gz"
ASTRA_VIDEO = ASTRA / "raw/astra-games/data/craftax-win/craftax-win.mp4"
LUNA_RUNS = LUNA / "luna_player_20261129/jax_luna"
CRAFTAX_TASK = "Descend to the Graveyard and defeat the Necromancer in Craftax Full."
SOKOBAN_TASK = "Cover every goal square with a box."
FAMILY = (
    ("descent", r"descend|stair|ladder|next floor"),
    ("combat", r"attack|kill|strike|defeat|fight|combat|slay|clear.*wave"),
    ("recovery", r"sleep|recover|heal|refill|drink|eat|rest"),
    ("craft", r"craft|smelt|enchant|forge|upgrade|make_|place |place_"),
    ("gather", r"harvest|gather|mine|collect|chop|stock"),
    ("explore", r"explor|scout|reveal|reach|move|retreat|sidestep|traverse|return"),
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        yield from map(json.loads, source)


@lru_cache(maxsize=None)
def file_hash(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def source(path, locator=None):
    return {"path": str(path), "locator": locator}


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def freeze(path, content):
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Regenerated content differs from the frozen artifact at {path}")
        return
    temp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def cohort(domain, ident, split, origin_split, outcome, step_unit, task, location, **extra):
    return {"domain": domain, "trajectory_id": ident, "split": split, "upstream_split": origin_split,
            "episode_outcome": outcome, "step_unit": step_unit, "global_task": task, "source": location,
            "retrieval_index_eligible": split == "train", **extra}


def row(episode, step, obs, instruction=None, image=None, *, goal_distance=None, distance_kind=None, progress=None,
        intended=None, actual=None, tick=None, intent_boundary=None, **extra):
    ident = episode["trajectory_id"]
    keys = ("split", "upstream_split", "episode_outcome", "step_unit", "global_task", "source", "retrieval_index_eligible")
    metadata = {k: episode[k] for k in keys} | {
        "goal_distance": goal_distance, "goal_distance_kind": distance_kind, "progress": progress,
        "semantic_label": actual, "semantic_intent_label": intended, "actual_label": actual,
        "intent_boundary": intent_boundary, "tick": tick, **extra,
    }
    return {"record_id": f"{ident}:{step:06d}", "domain": episode["domain"], "trajectory_id": ident,
            "step": step, "observation": obs, "instruction": instruction, "image": image, "metadata": metadata}


@lru_cache(maxsize=1)
def surfaces():
    layers = []
    for name in ASSET_NAMES:
        with Image.open(ASSETS / f"{name}.png") as image:
            layers.append(np.asarray(image.convert("RGB")))
    asset_digest = sha256("".join(file_hash(ASSETS / f"{name}.png") for name in ASSET_NAMES).encode()).hexdigest()
    return np.stack(layers), asset_digest


def render_sokoban(board):
    assets, digest = surfaces()
    shape = np.asarray(board.shape, dtype=np.uint32).tobytes()
    pixel_id = sha256(shape + board.astype(np.uint8).tobytes() + digest.encode()).hexdigest()
    height, width = board.shape
    file = Path("images") / f"sokoban-{pixel_id}.png"
    if not (OUT / file).exists():
        image = assets[board].transpose(0, 2, 1, 3, 4).reshape(height * 16, width * 16, 3)
        Image.fromarray(image).save(OUT / file)
    return str(file)


def push_lower_bound(board, goals):
    """Minimum matching Manhattan distance relaxes walls, other boxes and walking."""
    positions = np.argwhere(np.isin(board, (3, 4)))
    costs = np.abs(positions[:, None] - goals[None, :]).sum(axis=2)
    r, c = linear_sum_assignment(costs)
    return int(costs[r, c].sum())


def sokoban_rows(episode, boards, exact_goal=None):
    targets = np.argwhere(np.isin(boards[0], (2, 3, 6))) if exact_goal is None else np.argwhere(
        np.isin(tiles(from_rows(exact_goal)), (3, 4)))
    assert len(targets) == np.isin(boards[0], (3, 4)).sum()
    label = "full_board_box_matching_manhattan_lower_bound" if exact_goal is None else "exact_target_box_matching_manhattan_lower_bound"
    instruction = None if exact_goal is None else "Reach the following target board.\n" + "\n".join(exact_goal)
    for step, board in enumerate(boards):
        changes = None if step + 1 == len(boards) else board != boards[step + 1]
        actual = None if changes is None else "push_box" if np.any(np.isin(board[changes], (3, 4))) else (
            "move" if changes.any() else "no_change")
        occupancy = sum(board[tuple(position)] in (3, 4) for position in targets)
        grid = ["".join(SYMBOLS[int(x)] for x in line) for line in board]
        achieved = occupancy == len(targets) if exact_goal is None else grid == exact_goal
        yield row(episode, step, "\n".join(grid),
                  instruction if changes is not None else None, render_sokoban(board), goal_distance=push_lower_bound(board, targets),
                  distance_kind=label, progress=float(occupancy) / len(targets), actual=actual,
                  intended="reach_exact_state" if instruction and changes is not None else None,
                  intent_boundary=step == 0 if instruction and changes is not None else None,
                  symbolic={"grid": grid}, goal_observed=bool(achieved) if achieved or changes is None else None)


def sokoban_episodes():
    chosen = set()
    uri = INDEX.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        clean = db.execute("""
          SELECT t.trace_id,t.layout_id,t.frames,t.actions FROM trace_membership m JOIN traces t USING(trace_id)
          WHERE m.fixture=0 AND m.split='train' AND m.size=12 AND m.boxes=4 AND m.length BETWEEN 40 AND 72
          ORDER BY t.trace_id LIMIT 128
        """)
        for ident, layout, encoded, actions in clean:
            if layout in chosen:
                continue
            data = zlib.decompress(encoded)
            boards = np.frombuffer(data, dtype=np.uint8).reshape(-1, 12, 12)[:len(actions) + 1]
            initial = np.eye(7, dtype=np.float32)[boards[0]]
            checked = np.asarray([tiles(board) for board in verify_solution(initial, list(actions))])
            assert np.array_equal(checked, boards) and canonical_layout_id(initial) == layout
            split = "train" if len(chosen) < 6 else "development"
            chosen.add(layout)
            e = cohort("sokoban", f"sokoban-solver-{ident}", split, "train", "solved", "primitive", SOKOBAN_TASK,
                       source(INDEX, ident), family_id=layout, start_kind="ordinary_board", evidence="solution_replayed")
            yield e, list(sokoban_rows(e, boards))
            if len(chosen) == 9:
                break
    assert len(chosen) == 9
    failed_specs = {r["source_id"]: r for r in read(PILOT / "d_a/splits.json")["sources"]
                    if r["kind"] == "recorded_luna_failed_attempt"}
    log = PILOT / "luna_trials.jsonl"
    for attempt in jsonl(log):
        if attempt["trial_id"] not in failed_specs or attempt["goal"]["kind"] != "exact_state":
            continue
        spec = failed_specs[attempt["trial_id"]]
        state = from_rows(attempt["source_rows"])
        assert spec["layout_id"] == canonical_layout_id(state) and spec["layout_id"] not in chosen
        chosen.add(spec["layout_id"])
        actions = attempt["replay"]["actions"]
        snapshots = replay_fragment(SokobanSnapshot(tuple(attempt["source_rows"])), [r["action"] for r in actions])
        boards = np.asarray([tiles(from_rows(list(s.rows))) for s in snapshots])
        assert [state_hash(from_rows(list(s.rows))) for s in snapshots[1:]] == [a["after_sha256"] for a in actions]
        e = cohort("sokoban", f"sokoban-luna-{attempt['source_trial_id']}", "historical_evaluation", "test",
                   attempt["recorded_reason"], "primitive", "Reach the assigned target board.", source(log, spec["locator"]),
                   family_id=spec["layout_id"], start_kind="recorded_reachability_task", evidence="action_and_state_hash_replay",
                   original_sources=attempt["sources"])
        yield e, list(sokoban_rows(e, boards, attempt["goal"]["rows"]))


def coarse(text):
    return next((label for label, pattern in FAMILY if re.search(pattern, text.lower())), None) if text else None


def native_text(obs):
    public = ("view", "tiles", "face", "facing", "front", "underfoot", "entities", "items", "floor", "health", "food",
              "drink", "energy", "mana", "inventory", "armour", "spells", "ladder_open", "boss_vulnerable", "boss_hits",
              "sleeping", "resting", "neighbors")
    return encode({key: obs[key] for key in public if key in obs})


def native_symbolic(obs):
    return {"grid": obs.get("tiles", obs.get("view")), "inventory": obs["inventory"],
            "vitals": {key: obs[key] for key in ("health", "food", "drink", "energy", "mana")}}


def observed_craftax(before, after):
    if after["inventory"] != before["inventory"]:
        gains = {key for key, value in after["inventory"].items() if value > before["inventory"].get(key, 0)}
        if gains & {"pickaxe", "sword", "bow", "arrows", "torches"}:
            return "craft"
        if gains:
            return "gather"
    if any(after[key] > before[key] for key in ("food", "drink", "health")):
        return "recovery"
    return None


def astra_symbolic(obs):
    inventory = re.search(r"^\[Inv\] (.+)$", obs, re.M)
    vitals = re.findall(r"\b(HP|Food|Drink|Energy|Mana):(\d+)/\d+", obs)
    return {"grid": obs.split("\n\n", 1)[0].splitlines(),
            "inventory": {key.lower(): int(value) for key, value in re.findall(r"(\w+):(\d+)", inventory[1])} if inventory else {},
            "vitals": {key.lower(): int(value) for key, value in vitals}}


def supplement_episodes():
    path = LUNA / "corpus/native_supplement.jsonl.gz"
    counters = Counter()
    for trace in jsonl(path):
        key = (trace["split"], trace["success"])
        if counters[key] >= 2:
            continue
        counters[key] += 1
        assert trace["replay_verified"] and trace["initialization"] == "unmodified_native_reset"
        ident, obs, steps = trace["episode_id"], trace["observations"], trace["steps"]
        assert len(obs) == len(steps) + 1
        task = trace["task"]["instruction"]
        table_marks = [e["action_index"] for e in trace["table_events"][:1]]
        stage_marks = [value["action"] for value in trace["milestones"]] + table_marks
        total_stages = len(trace["task"]["milestones"]) + int(trace["task"]["place_table"])
        ep = cohort("craftax", f"craftax-native-{ident}", trace["split"], trace["split"], trace["outcome"], "primitive", task,
                    source(path, ident), seed=trace["seed"], family_id=trace["world_id"], start_kind="ordinary_reset",
                    evidence="native_reset_replay", controller=trace["controller"])
        records, tick = [], 0
        for step, view in enumerate(obs):
            stage = sum(step >= hit for hit in stage_marks)
            terminal = step == len(steps)
            observed = None if terminal else "craft" if step + 1 in table_marks else observed_craftax(view, obs[step + 1])
            records.append(row(ep, step, native_text(view), goal_distance=total_stages - stage,
                               distance_kind="remaining_recipe_milestones_proxy", progress=stage / total_stages,
                               actual=observed, tick=tick, floor=0, symbolic=native_symbolic(view),
                               goal_observed=trace["success"] if terminal else True if stage == total_stages else None))
            if step < len(steps):
                tick += steps[step]["native_ticks"]
        yield ep, records


def luna_episodes(*, corrected=False):
    archive_splits = {1002428881: "train", 2241103373: "train", 2457548129: "development"}
    for seed, split in archive_splits.items():
        folder = LUNA_RUNS / str(seed)
        episode_file = folder / "episode.json"
        episode = read(episode_file)
        proof = read(folder / "verified_replay.json")
        assert proof["cold_replay"] and proof["action_hash"] == file_hash(folder / "actions.bin") == episode["action_hash"]
        parts = [read(path) for path in sorted((folder / "turns").glob("*.json"))]
        assert [p["index"] for p in parts] == list(range(len(parts))) and parts[0]["observation"]["tick"] == 0
        split = split if corrected else "training_archive_only"
        ep = cohort("craftax", f"craftax-luna-work-{seed}", split, "train", episode["reason"], "decision",
                    CRAFTAX_TASK, source(episode_file, episode["trial"]), seed=seed, family_id=f"native-full-{seed}",
                    start_kind="ordinary_reset", evidence="ordinary_reset_cold_replay", controller="luna_with_scripted_work")
        records = []
        for step, part in enumerate(parts + [None]):
            obs = part["observation"] if part else parts[-1]["next"]
            decision = (part["decision"] if part else None) or {}
            instruction = decision.get("intent")
            floor, hits = obs["floor"], obs.get("boss_hits", 0)
            if corrected and part is None:
                assert (floor, obs["tick"]) == (episode["end"]["floor"], episode["end"]["tick"])
                hits = episode["end"]["hits"]
            nxt = part["next"] if part else obs
            boss_delta = part["boss_hits_delta"] if corrected and part else nxt.get("boss_hits", 0) - hits
            actual = "descent" if nxt["floor"] > floor else "combat" if boss_delta > 0 else (
                observed_craftax(obs, nxt) if part else None)
            completed = floor + hits / 8
            records.append(row(ep, step, native_text(obs), instruction, goal_distance=9 - completed,
                               distance_kind="remaining_floors_and_eighth_strikes_proxy", progress=completed / 9,
                               intended=coarse(instruction), actual=actual, tick=obs["tick"],
                               intent_boundary=bool(instruction), floor=floor, symbolic=native_symbolic(obs),
                               goal_observed=episode["won"] if part is None else True if hits == 8 else None))
        yield ep, records


def astra_episode():
    recorded = list(jsonl(ASTRA_LOG))
    assert len(recorded) == 6184 and [d["d"] for d in recorded] == list(range(1, 6185))
    assert all(a["obs_after"] == b["obs"] for a, b in zip(recorded, recorded[1:])) and recorded[-1]["terminal"]
    ep = cohort("craftax", "craftax-public-astra-dd56e0b", "public_reference", "external", "win", "decision", CRAFTAX_TASK,
                source(ASTRA_LOG, "d=1..6184+final_obs"), family_id="astra-dd56e0b-only-public-episode",
                start_kind="ordinary_reset_reported_by_author", evidence="public_observation_pairs", controller="gpt-6-astra")
    out, previous = [], None
    for index, value in enumerate(recorded + [None]):
        view = value["obs"] if value else recorded[-1]["obs_after"]
        tick = value["tick"] if value else recorded[-1]["tick_after"]
        obs = re.sub(r"\s*\bT:\s*\d+(?:\.\d+)?", "", view)
        floor = value["floor"] if value else 8
        instruction = value["intent"] if value and value["tool"] != "think" else None
        intended = coarse(instruction)
        after_floor = recorded[index + 1]["floor"] if index + 1 < len(recorded) else floor
        effect = "descent" if after_floor > floor else coarse(" ".join(value["ach"])) if value else None
        completion = floor + int(value is None)
        out.append(row(ep, index + 1, obs, instruction, goal_distance=9 - completion,
                       distance_kind="remaining_descents_plus_boss_terminal_proxy", progress=completion / 9,
                       intended=intended, actual=effect, tick=tick, floor=floor,
                       intent_boundary=bool(instruction and instruction != previous),
                       raw_source=value["source"] if value else source(ASTRA_LOG, "final_obs"),
                       symbolic=astra_symbolic(obs), goal_observed=True if value is None else None))
        previous = instruction
    assert {r["metadata"]["floor"] for r in out} == set(range(9))
    return ep, out


def archive_inventory():
    entries = []
    for path, purpose in (
        (Path("CaRL-Clipstral-experiment.zip"), "implementation snapshot, no inference weights or trajectories"),
        (Path("../Hierarchical_Planning_with_Policy_Relative_Temporal_Scales_25_11_2026.zip"), "submitted proposal source"),
        (Path("../data/craftax_intents_terra_codex/runs.zip"), "six historical recordings without reset configuration or RNG"),
    ):
        if not path.is_file():
            entries.append({"path": str(path), "purpose": purpose, "present": False})
            continue
        with ZipFile(path) as archive:
            assert archive.testzip() is None
            record = {"path": str(path), "sha256": file_hash(path), "purpose": purpose,
                      "members": [{"name": member.filename, "bytes": member.file_size} for member in archive.infolist()]}
            if "VALIDATION.json" in archive.namelist():
                manifest = json.loads(archive.read("VALIDATION.json"))
                assert all(sha256(archive.read(f"changed-files/{name}")).hexdigest() == digest
                           for name, digest in manifest["files_sha256"].items())
                record |= {"verified_payload_members": len(manifest["files_sha256"]), "base_commit": manifest["base_commit"],
                           "feature_commit": manifest["commit"], "pretrained_inference_in_bundle": manifest["pretrained_inference"]}
            entries.append(record)
    freeze(OUT / "archive_inventory.json", json.dumps({"archives": entries, "model_api_calls": 0}, indent=2) + "\n")


def extended_archive():
    """Version the corrected controller archive while retaining the frozen v1 input."""
    destination = OUT / "archive-v2"
    destination.mkdir(exist_ok=True)
    base = read(OUT / "sources.json")
    original = OUT / "records.jsonl"
    assert base["record_file_sha256"] == file_hash(original)
    episodes, replacement = {}, {}
    for ep, records in luna_episodes(corrected=True):
        episodes[ep["trajectory_id"]] = ep
        replacement.update((r["record_id"], r) for r in records)
    holdout = {r["seed"] for r in read(LUNA / "corpus/holdout_seeds.json")["rows"]} | {
        r["seed"] for r in read(LUNA / "luna_only_20261129/session_20261130/protected_dispositions.json")["cells"]
    }
    train_sources = (LUNA / "luna_only_20261129/calibration_400/manifest.json",
                     LUNA / "luna_only_20261129/session_20261130/scale_repair/trajectory_coverage/manifest.json")
    documented = {row["seed"] for path in train_sources for row in read(path)["contexts"] if row["split"] == "train"}
    assert all(ep["seed"] in documented and ep["seed"] not in holdout for ep in episodes.values())
    records, changed = [], 0
    for old in jsonl(original):
        new = replacement.pop(old["record_id"], None)
        if new:
            assert all(new[key] == old[key] for key in ("trajectory_id", "step", "domain", "observation", "instruction"))
            changed += 1
        record = new or old
        if record["image"]:
            record["image"] = "../" + record["image"]
        records.append(record)
    assert not replacement and changed == 119
    new_path = destination / "records.jsonl"
    freeze(new_path, "".join(encode(r) + "\n" for r in records))
    manifest = {**base, "schema": 2, "base_record_file_sha256": file_hash(original), "record_file_sha256": file_hash(new_path),
                "episodes": [{**ep, **episodes.get(ep["trajectory_id"], {})} for ep in base["episodes"]],
                "corrections": {"luna_archive_decisions": changed, "split": "two upstream train trajectories in train and a third in development",
                                "terminal_strikes": "exact cold-replay summary, because legacy next observation omits strike count",
                                "combat_achievements": "per-decision verified boss_hits_delta"},
                "split_sources": [{"path": str(path), "sha256": file_hash(path)} for path in train_sources]}
    counts = Counter((e["domain"], e["split"]) for e in manifest["episodes"])
    manifest["episode_counts"] = [{"domain": d, "split": split, "count": n} for (d, split), n in sorted(counts.items())]
    freeze(destination / "sources.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return {"record_file": str(new_path), "archive_rows_changed": changed, "total_records": len(records)}


def visual_subset():
    """Align observed decision ticks with the source video and crop away its HUD."""
    from carl.icl.trajectory_embeddings.data import FRAME_SELECTION_VERSION, extract_astra_video_frames

    video_meta = ASTRA_VIDEO.with_name("meta.json")
    fps = read(video_meta)["fps"]
    assert fps == 8
    original = OUT / "records.jsonl"
    astra = [record for record in jsonl(original) if record["trajectory_id"] == "craftax-public-astra-dd56e0b"]
    length = 33
    first_windows = []
    for floor in range(9):
        start = next(index for index in range(len(astra) - length + 1)
                     if all(row["metadata"]["floor"] == floor for row in astra[index:index + length]))
        first_windows.append((start, start + length))
    windows = first_windows + [(len(astra) - length, len(astra))]
    steps = sorted({index for start, stop in windows for index in range(start, stop)})
    assert len(steps) == 330 and all(x["metadata"]["floor"] == 8 for x in astra[-length:])
    destination = OUT / "astra-visual"
    crop_dir = destination / "world_tiles"
    crop_dir.mkdir(parents=True, exist_ok=True)
    audits = [1558, 1559]  # Same world tick before and after the published think decision.
    selected = [astra[index] for index in steps + audits]
    frames = extract_astra_video_frames([
        {**r, "metadata": {**r["metadata"], "video_time_seconds": (r["metadata"]["tick"] + 0.5) / fps}}
        for r in selected
    ], ASTRA_VIDEO, destination / "source_frames", workers=1)
    assert frames[-1]["metadata"]["tick"] == frames[-2]["metadata"]["tick"] == 5026
    assert frames[-1]["image"] == frames[-2]["image"] and frames[-1]["observation"] == frames[-2]["observation"]
    fractions = read(Path(frames[0]["image"]).parent / "manifest.json")["presentation_timestamps"]
    assert len(fractions) == 19_974 and all(time == index / fps for index, time in enumerate(fractions))
    output = []
    for frame in frames[:-len(audits)]:
        meta = frame["metadata"]
        assert meta["presentation_frame_index"] == meta["tick"]
        with Image.open(frame["image"]) as image:
            assert image.size == (176, 208)
            crop = image.convert("RGB").crop((0, 0, 176, 144))
        path = crop_dir / f"tick-{meta['tick']:05d}.png"
        if not path.exists():
            crop.save(path)
        else:
            with Image.open(path) as old:
                assert old.tobytes() == crop.tobytes()
        output.append({**frame, "image": str(path.relative_to(destination)), "metadata": {
            **meta, "image_public_view": "astra_published_video_world_tiles_hud_excluded", "image_file_sha256": file_hash(path),
        }})
    records_path = destination / "records.jsonl"
    freeze(records_path, "".join(encode(r) + "\n" for r in output))
    manifest = {"schema": 1, "model_api_calls": 0, "record_file_sha256": file_hash(records_path),
                "source_corpus_sha256": file_hash(original), "video_sha256": file_hash(ASTRA_VIDEO),
                "video_meta_sha256": file_hash(video_meta), "presentation": {"fps": fps, "frames": len(fractions),
                    "method": FRAME_SELECTION_VERSION, "matches_world_tick": True, "same_tick_1559_1560_verified": True},
                "crop": {"source_size": [176, 208], "box_xyxy": [0, 0, 176, 144], "purpose": "11×9 recorded world tiles, HUD excluded"},
                "windows": [{"first_decision": start + 1, "last_step": stop, "length": stop - start,
                             "floor": astra[start]["metadata"]["floor"]} for start, stop in windows],
                "decisions_or_terminal": len(output), "episodes": 1, "non_model_fields": ["tick", "floor", "source", "action outcomes"],
                "eligible_for_retrieval": False, "interpretation": "Recorded public video view, paired with the same decision's glyph text."}
    freeze(destination / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return {"record_file": str(records_path), "records": len(output), "windows": len(windows), "models": 0}


def matched_visual():
    destination = OUT / "matched-visual"
    destination.mkdir(exist_ok=True)
    inputs = (("sokoban", OUT / "archive-v2/records.jsonl", OUT / "archive-v2/sources.json"),
              ("craftax", OUT / "astra-visual/records.jsonl", OUT / "astra-visual/manifest.json"))
    records, pins = [], []
    for domain, records_file, manifest_file in inputs:
        assert read(manifest_file)["record_file_sha256"] == file_hash(records_file)
        selected = [record for record in jsonl(records_file) if record["domain"] == domain]
        for record in selected:
            path = (records_file.parent / record["image"]).resolve(strict=True)
            assert path.is_relative_to(OUT.resolve()) and not re.search(r"\b(?:T|tick|step|decision)\s*[:=]\s*\d+",
                                                                        record["observation"], flags=re.I)
            records.append({**record, "image": os.path.relpath(path, destination)})
        pins.append({"domain": domain, "records": str(records_file), "record_file_sha256": file_hash(records_file),
                     "manifest": str(manifest_file), "manifest_file_sha256": file_hash(manifest_file), "rows": len(selected)})
    assert len({r["record_id"] for r in records}) == len(records)
    assert len({(r["domain"], r["trajectory_id"], r["step"]) for r in records}) == len(records)
    out = destination / "records.jsonl"
    freeze(out, "".join(encode(r) + "\n" for r in records))
    result = {"record_file": str(out), "records": len(records), "record_file_sha256": file_hash(out),
              "trajectories": len({record["trajectory_id"] for record in records}), "inputs": pins,
              "duplicates": 0, "explicit_observation_clocks": 0, "model_api_calls": 0,
              "purpose": "paired Clipstral modality subset, relative image links, same record IDs and text"}
    freeze(destination / "manifest.json", json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result


def shuffle_donors():
    """Use accepted, non-overlapping training intent texts as a negative control."""
    source_manifest = read(OUT / "sources.json")
    episodes = source_manifest["episodes"]
    blocked_geometry = {episode["family_id"] for episode in episodes}
    blocked_seeds = {r["seed"] for r in read(LUNA / "corpus/holdout_seeds.json")["rows"]} | {
        e["seed"] for e in episodes if "seed" in e
    }
    craftax_sources_path = LUNA / "corpus/sources.jsonl"
    craftax = {record["episode_id"]: record for record in jsonl(craftax_sources_path) if record["kind"] == "episode"}
    files = (("sokoban", PILOT / "d_a/sokoban/D_A.jsonl"), ("craftax", PILOT / "d_a/craftax/D_A.jsonl"),
             ("craftax", LUNA / "annotations/D_A.jsonl"))
    seen, lines = set(), []
    for domain, path in files:
        for line, label in enumerate(jsonl(path), 1):
            if label["split"] != "train" or label["validation"].get("accepted") is not True:
                continue
            instruction = str(label.get("instruction") or label["intent"].get("instruction") or "").strip()
            if not instruction:
                continue
            source_id = label["source_id"]
            if domain == "sokoban":
                geometry = label["layout_id"]
            else:
                origin = craftax.get(source_id)
                if not origin or origin["split"] != "train" or origin["seed"] in blocked_seeds:
                    continue
                if origin["verification"] != "native_replay_manifest" or origin["seed"] is None:
                    continue
                geometry = origin["geometry_id"]
            if geometry is None or geometry in blocked_geometry or (domain, source_id, instruction) in seen:
                continue
            seen.add((domain, source_id, instruction))
            ep = cohort(domain, f"shuffle-donor-{domain}-{source_id}", "train", "train", "not_encoded", "source_row",
                        None, source(path, line))
            lines.append(row(ep, len(lines), "", instruction, donor_only=True, retrieval_index_eligible=False,
                             evidence="accepted_d_a", family_id=geometry, source_record_id=label["record_id"]))
    counts = Counter(record["domain"] for record in lines)
    assert set(counts) == {"sokoban", "craftax"} and all(counts[domain] > 4 for domain in counts)
    out = OUT / "shuffle_donors.jsonl"
    freeze(out, "".join(encode(r) + "\n" for r in lines))
    freeze(OUT / "shuffle_donors_manifest.json", json.dumps({
        "corpus_sha256": file_hash(OUT / "records.jsonl"), "file_sha256": file_hash(out), "records": len(lines),
        "by_domain": dict(counts), "donor_episodes": len({line["trajectory_id"] for line in lines}),
        "heldout_seed_or_geometry_overlap": 0, "source_files": [
            {"path": str(p), "sha256": file_hash(p)} for p in (craftax_sources_path, *(path for _, path in files))],
        "policy": "Train-only native evidence, text-only shuffled controls, no end observation or retrieval example.",
    }, indent=2, ensure_ascii=False) + "\n")
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shuffle-donors-only", action="store_true", help="add separate controls to a prepared corpus")
    parser.add_argument("--archive-extended", action="store_true", help="version the corrected legacy Luna archive and split")
    parser.add_argument("--astra-visual-subset", action="store_true", help="extract paired Astra world images from the local video")
    parser.add_argument("--matched-visual", action="store_true", help="combine the Sokoban and paired Astra images for diagnosis")
    args = parser.parse_args()
    if os.environ.get("CARL_CAMPAIGN_MAX_USD") != "0":
        raise ValueError("Offline trajectory preparation requires CARL_CAMPAIGN_MAX_USD=0")
    if args.shuffle_donors_only:
        print(encode({"shuffle_donors": shuffle_donors(), "model_api_calls": 0}))
        return
    if args.archive_extended:
        archive_inventory()
        print(encode({**extended_archive(), "model_api_calls": 0}))
        return
    if args.astra_visual_subset:
        print(encode(visual_subset()))
        return
    if args.matched_visual:
        print(encode(matched_visual()))
        return
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    episodes, records = [], []
    for ep, steps in [*sokoban_episodes(), *supplement_episodes(), *luna_episodes(), astra_episode()]:
        assert steps and [r["step"] for r in steps] == list(range(steps[0]["step"], steps[-1]["step"] + 1))
        episodes.append({**ep, "records": len(steps), "first_step": steps[0]["step"], "last_step": steps[-1]["step"],
                         "available_pair_counts": {k: max(0, len(steps) - k) for k in (1, 4, 8, 16, 32)}})
        records.extend(steps)
    assert len({r["record_id"] for r in records}) == len(records)
    assert len({e["family_id"] for e in episodes}) == len(episodes)
    holdout = {r["seed"] for r in read(LUNA / "corpus/holdout_seeds.json")["rows"]}
    assert not holdout.intersection(e.get("seed") for e in episodes)
    freeze(OUT / "records.jsonl", "".join(encode(r) + "\n" for r in records))
    counts = Counter((e["domain"], e["split"]) for e in episodes)
    inputs = {Path(e["source"]["path"]) for e in episodes} | {ASTRA / "manifest.json", ASTRA_VIDEO, PILOT / "d_a/splits.json"}
    metadata = {"schema": 1, "model_api_calls": 0, "episodes": episodes, "records": len(records),
                "record_file_sha256": file_hash(OUT / "records.jsonl"),
                "inputs": [{"path": str(p), "sha256": file_hash(p)} for p in sorted(inputs)],
                "episode_counts": [{"domain": d, "split": split, "count": n} for (d, split), n in sorted(counts.items())],
                "source_policy": "No future metadata in observations. Historical test episodes are analysis-only.",
                "image_notes": "Native Sokoban tile renders. Astra video is available for a separately aligned subset."}
    freeze(OUT / "sources.json", json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    archive_inventory()
    print(encode({"records": len(records), "episodes": len(episodes), "counts": metadata["episode_counts"],
                  "shuffle_donors": shuffle_donors(), "model_api_calls": 0}))


if __name__ == "__main__":
    main()
