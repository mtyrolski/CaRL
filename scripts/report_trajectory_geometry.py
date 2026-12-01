"""Summarise matched full-space trajectory geometry from completed local runs."""

import argparse
import csv
import hashlib
import json
import os
import shlex
from collections import defaultdict
from pathlib import Path
from statistics import mean

from carl.icl.trajectory_embeddings.geometry_metrics import _interval

STUDY = Path("analysis/icl/trajectory_embeddings")
HORIZONS = (1, 4, 8, 16, 32)
DOMAINS = ("sokoban", "craftax")
CORE_MODELS = ("qwen", "clipstral")
GROUP_KEYS = ("scope", "domain", "global_task", "step_unit", "population")
METRIC_KEYS = ("metric", "goal_distance_kind", "distance_basis", "analysis_variant")
SAMPLING = ("seed", "max_pairs_per_episode", "max_queries_per_episode", "future_band_observed_positions",
            "bootstrap_draws", "time_match_radius", "semantic_query_split", "semantic_gallery_split", "independent_unit", "definitions")
OBS = "observation_text"
CONDITION_NAMES = {
    OBS: "Observation", "symbolic_state": "Public symbols", "tfidf": "Character TF-IDF",
    "observation_with_rules": "Rules", "observation_with_task": "Task",
    "observation_with_instruction": "Actual intent", "observation_with_shuffled_instruction": "Shuffled intent",
    "observation_with_rules_and_instruction": "Rules + actual intent",
    "observation_with_rules_and_shuffled_instruction": "Rules + shuffled intent", "instruction_text": "Intent only",
    "image": "Image", "image_rules_fusion": "Image + rules", "image_instruction_fusion": "Image + actual intent",
    "image_shuffled_instruction_fusion": "Image + shuffled intent",
}
MODEL_NAMES = {"qwen": "Qwen3", "clipstral": "Clipstral"}
TEMPORAL = "temporal_nonoverlapping_cosine_distance_spearman"
AFTER_PROGRESS = "temporal_progress_adjusted_spearman"
FUTURE = "retrieval_exact_next_hit_at_1"
SEMANTIC = "semantic_cross_episode_precision_at_1"
GOAL = "observed_goal_reference_spearman"
METRIC_NAMES = {TEMPORAL: "Temporal rank correlation", AFTER_PROGRESS: "Temporal rank after progress adjustment",
                FUTURE: "Next anchor Hit@1", SEMANTIC: "Observed effect Precision@1", GOAL: "Similarity to observed goal"}
CONTROL_CONDITIONS = {"symbolic_state", "tfidf"}
MODES = {
    "public_state_baselines": (("tfidf", "symbolic_state"),),
    "public_state": ((OBS, "symbolic_state"), (OBS, "tfidf"),
                     ("observation_with_rules", OBS), ("observation_with_task", OBS)),
    "intent_control": (("observation_with_instruction", "observation_with_shuffled_instruction"),
                       ("observation_with_rules_and_instruction", "observation_with_rules_and_shuffled_instruction"),
                       ("observation_with_instruction", OBS), ("instruction_text", OBS)),
    "images": (("image", OBS), ("image_rules_fusion", "image"), ("image_instruction_fusion", "image_shuffled_instruction_fusion")),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def values(row, keys):
    return tuple(row.get(key) for key in keys)


def metric_identity(row):
    return (*values(row, GROUP_KEYS), row["condition"], *values(row, METRIC_KEYS))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def atomic(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def csv_value(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def audit_csv(path, expected):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        observed = list(reader)
    require(len(observed) == len(expected), f"CSV/JSON cardinality mismatch at {path}")
    for row, truth in zip(observed, expected, strict=True):
        require(truth.keys() <= columns and row == {key: csv_value(truth.get(key)) for key in columns},
                f"CSV/JSON row mismatch at {path}")


def selection_status(path, fixture, baselines=False):
    selection_file, manifest_file = path / "selection.json", path / "inference/run.json"
    if not selection_file.is_file() or not baselines and not manifest_file.is_file():
        return {"status": "awaiting_model_artifacts", "path": str(path)}, None
    selection = read(selection_file)
    require(selection["new_model_api_calls"] == 0, f"Selection contains external inference in {path}")
    require(selection["anchor_count"] == len(selection["windows"]), f"Incorrect sealed anchor count in {path}")
    require(all(history and history[-1] == ident for ident, history in selection["windows"].items()),
            f"Invalid causal anchor windows in {path}")
    require(all(selection["anchors_with_history"][str(k)] == sum(len(history) >= k for history in selection["windows"].values())
                for k in selection["horizons"]), f"Sealed per-horizon history count differs in {path}")
    info = {"path": str(path), "selection_sha256": sha(selection_file),
            "input_sha256": selection["input_sha256"], "donors_sha256": selection["donors_sha256"],
            "plan_sha256": selection["plan_sha256"], "windows_sha256": digest(selection["windows"]),
            "anchors": selection["anchor_count"], "support_records": selection["support_count"],
            "anchors_with_history": selection["anchors_with_history"], "declared_horizons": selection["horizons"]}
    if baselines:
        info.update(model="Public symbolic state and training character TF-IDF", revision=None)
    else:
        manifest = read(manifest_file)
        require(bool(manifest.get("report_fixture")) == fixture, f"Unexpected fixture provenance in {path}")
        require(selection["plan_sha256"] == manifest["plan_signature"], f"Selection and inference plan differ in {path}")
        info.update(inference_manifest_sha256=sha(manifest_file), condition_counts=manifest["condition_counts"],
                    inference_omissions=manifest["omitted"], model=manifest["model"].get("model_id"),
                    revision=manifest["model"].get("revision"))
        if not manifest["complete"]:
            return info | {"status": "inference_incomplete"}, None
        for filename, hash_key in (("rows.jsonl", "rows_sha256"), ("embeddings.npy", "embeddings_sha256")):
            artifact = manifest_file.parent / filename
            require(artifact.is_file() and sha(artifact) == manifest[hash_key], f"Inference artefact digest mismatch: {artifact}")
            info[hash_key] = manifest[hash_key]
        timing_file = path / "inference_timing.json"
        if timing_file.is_file():
            timing = read(timing_file)
            require(timing["manifest_signature"] == manifest["signature"] and timing["external_model_calls"] == 0,
                    f"Local inference timing provenance differs in {path}")
            info.update(local_inference_timing=timing, inference_timing_sha256=sha(timing_file))
    if not (path / "analysis.json").is_file():
        return info | {"status": "awaiting_sealed_analysis"}, None
    analysis = read(path / "analysis.json")
    require(analysis["external_model_calls"] == 0, f"Unexpected external model calls in {path}")
    return info | {"status": "analysis_sealed", "analysis_sha256": sha(path / "analysis.json"),
                   "window_pooling": analysis["window_pooling"]}, analysis["balanced_scopes"]


def load_run(path, arm, track, fixture, source):
    run, matrix = selection_status(path, fixture, baselines=track == "baselines")
    if source and run.get("input_sha256"):
        require(run["input_sha256"] == sha(source), f"The requested corpus does not match {arm}")
    run.update(arm=arm, track=track)
    if matrix is None:
        return run, {}
    pins, documents = [], {}
    for k in run["declared_horizons"]:
        for domain in DOMAINS:
            folder = path / "metrics" / f"k{k}" / domain
            if domain not in matrix.get(str(k), {}):
                pins.append({"horizon": k, "domain": domain, "status": "no_eligible_windows"})
                continue
            metric_file = folder / "geometry_metrics.json"
            required = [metric_file, *(folder / f"geometry_{kind}.csv" for kind in ("coverage", "metrics", "episode_metrics",
                                                                                    "paired_deltas", "semantic_class_support"))]
            require(all(f.is_file() for f in required), f"Analysis claims a missing result cell: {folder}")
            doc = read(metric_file)
            for name in ("coverage", "metrics", "episode_metrics", "paired_deltas", "semantic_class_support"):
                audit_csv(folder / f"geometry_{name}.csv", doc[name])
            for item in doc["coverage"]:
                require(item.get("domain") == domain, f"Domain mismatch in {metric_file}")
                require(item["matched_anchors"] <= run["anchors_with_history"][str(k)], f"Out-of-roster anchors in {metric_file}")
                if item.get("population") == "public_reference":
                    require(item["episodes"] <= 1, "Astra public reference must count as at most one episode")
            for row in doc["metrics"]:
                require(row["measured_episodes"] > 1 or row["ci95_low"] is None and row["ci95_high"] is None,
                        f"A single-episode metric cannot have a confidence interval in {metric_file}")
            documents[k, domain] = doc
            pins.append({"horizon": k, "domain": domain, "status": "loaded",
                         "sources": [{"path": str(file), "sha256": sha(file)} for file in required]})
    run["metric_cells"] = pins
    return run, documents


def compare_core_pins(runs):
    first, second = [runs[("core", arm)] for arm in CORE_MODELS]
    keys = ("input_sha256", "donors_sha256", "plan_sha256", "windows_sha256", "declared_horizons", "anchors_with_history")
    if not all(key in arm for arm in (first, second) for key in keys):
        return "waiting_for_both_selections"
    if values(first, keys) != values(second, keys):
        return "incompatible_frozen_selections"
    if first["status"] != "analysis_sealed" or second["status"] != "analysis_sealed":
        return "matched_selection_awaiting_both_analyses"
    return "matched_frozen_inputs" if first["window_pooling"] == second["window_pooling"] else "incompatible_pooling"


def paired(x, y, x_docs, y_docs, *, label, left, right, contrasts, omissions):
    if not all(item.get("status") == "compared" for item in (x, y)):
        return
    group = values(x, GROUP_KEYS)
    keys = ("anchor_ids_sha256", "matched_anchors", "episodes", "splits", "sources", "episode_outcomes", "conditions")
    if values(x, keys) != values(y, keys) or values(x_docs, SAMPLING) != values(y_docs, SAMPLING):
        omissions.append(left | {"comparison": label, "reference": right["arm"], "reason": "incompatible_anchor_cohort_or_sampling"})
        return
    first, second = {}, {}
    for doc, side, index in ((x_docs, left, first), (y_docs, right, second)):
        for row in doc["episode_metrics"]:
            if values(row, GROUP_KEYS) != group or row["condition"] != side["condition"]:
                continue
            metric = values(row, METRIC_KEYS)
            episodes = index.setdefault(metric, {})
            require(row["episode"] not in episodes, f"Duplicate per-episode metric for {side}")
            episodes[row["episode"]] = row
    for metric in sorted(set(first) & set(second), key=str):
        a = first[metric]
        b = second[metric]
        require(set(a) == set(b), f"Unmatched episodes for sealed metric {metric}")
        available = sorted(episode for episode, row in a.items() if row["estimate"] is not None and b[episode]["estimate"] is not None)
        basis = ("anchor_records", "denominator", "eligible_queries", "sampled_queries", "chance")
        require(all(values(a[episode], basis) == values(b[episode], basis) for episode in available),
                f"Unmatched per-episode denominator or gallery for {metric}")
        changes = [a[episode]["estimate"] - b[episode]["estimate"] for episode in available]
        identity = (*group, *metric, label, left["arm"], left["condition"], right["arm"], right["condition"], left["horizon"])
        low, high = _interval(changes, x_docs["bootstrap_draws"], x_docs["seed"], tuple(str(item) for item in identity))
        contrasts.append(dict(zip(GROUP_KEYS, group, strict=True)) | dict(zip(METRIC_KEYS, metric, strict=True)) | left | {
            "comparison": label, "reference_arm": right["arm"], "reference_condition": right["condition"],
            "matched_anchors": x["matched_anchors"], "anchor_ids_sha256": x["anchor_ids_sha256"],
            "assigned_episodes": len(a), "paired_episodes": len(available),
            "denominator_each": sum(a[episode]["denominator"] for episode in available),
            "left_estimate_on_pairs": mean(a[episode]["estimate"] for episode in available) if changes else None,
            "right_estimate_on_pairs": mean(b[episode]["estimate"] for episode in available) if changes else None,
            "delta": mean(changes) if changes else None, "ci95_low": low, "ci95_high": high,
            "status": "measured" if changes else "no_measured_episode_pairs",
            "measured_episode_ids_sha256": digest(available),
        })


def collect(args):
    sources = [("core", arm, args.core / arm) for arm in CORE_MODELS]
    baselines = args.core / "baselines"
    if baselines.is_dir():
        sources.append(("baselines", "baselines", baselines))
    for spec in args.extra:
        track, eq, path_str = spec.partition("=")
        require(bool(eq and track and path_str and track not in {"core", "baselines"}), "Use --extra NAME=RUN_DIRECTORY")
        path = Path(path_str)
        sources.append((track, path.name, path))
    keys = [(track, arm) for track, arm, _ in sources]
    require(len(keys) == len(set(keys)), "Report input roles must be unique")
    catalogue, documents = {}, {}
    for track, arm, path in sources:
        catalogue[track, arm], documents[track, arm] = load_run(path, arm, track, args.fixture,
                                                               args.core_input if track in {"core", "baselines"} else None)
    binding = compare_core_pins(catalogue)
    coverage, results, contrasts, omissions = [], [], [], []
    for (track, arm), cells in documents.items():
        for (horizon, _), doc in cells.items():
            arm_fields = {"track": track, "arm": arm, "horizon": horizon}
            by_group = {values(row, GROUP_KEYS): row for row in doc["coverage"]}
            require(len(by_group) == len(doc["coverage"]), f"Repeated scope and cohort for {arm_fields}")
            coverage.extend(arm_fields | row for row in doc["coverage"])
            per_metric = defaultdict(list)
            for entry in doc["episode_metrics"]:
                per_metric[metric_identity(entry)].append(entry)
            for row in doc["metrics"]:
                scope = by_group[values(row, GROUP_KEYS)]
                episodes = per_metric[metric_identity(row)]
                measured = [entry for entry in episodes if entry["estimate"] is not None]
                require(len({entry["episode"] for entry in episodes}) == len(episodes) == row["episodes"]
                        and len(measured) == row["measured_episodes"]
                        and sum(entry["denominator"] for entry in episodes) == row["denominator"],
                        f"Episode denominators do not reconstruct the aggregate for {arm_fields}")
                results.append(arm_fields | row | {"matched_anchors": scope["matched_anchors"],
                                                   "anchor_ids_sha256": scope["anchor_ids_sha256"],
                                                   "denominator_measured": sum(entry["denominator"] for entry in measured),
                                                   "encoder_revision": catalogue[track, arm]["revision"]})
            for cohort in by_group.values():
                for condition, reference in MODES.get(cohort["scope"], ()):
                    if {condition, reference}.issubset(cohort["conditions"]):
                        paired(cohort, cohort, doc, doc, label="conditioning_or_control",
                               left=arm_fields | {"condition": condition}, right=arm_fields | {"condition": reference},
                               contrasts=contrasts, omissions=omissions)
    if binding == "matched_frozen_inputs":
        qwen, clip = (documents["core", arm] for arm in CORE_MODELS)
        for (horizon, domain) in sorted(set(qwen) | set(clip)):
            if (horizon, domain) not in qwen or (horizon, domain) not in clip:
                omissions.append({"track": "core", "arm": "clipstral", "horizon": horizon, "domain": domain,
                                  "comparison": "clipstral_minus_qwen", "reason": "missing_comparison_cell"})
                continue
            first, second = clip[horizon, domain], qwen[horizon, domain]
            other = {values(r, GROUP_KEYS): r for r in second["coverage"]}
            for cohort in first["coverage"]:
                reference = other.get(values(cohort, GROUP_KEYS))
                if reference is None:
                    omissions.append({"track": "core", "arm": "clipstral", "horizon": horizon, "domain": domain,
                                      "comparison": "clipstral_minus_qwen", "reason": "missing_comparison_cohort",
                                      **dict(zip(GROUP_KEYS, values(cohort, GROUP_KEYS), strict=True))})
                    continue
                for condition in sorted(set(cohort["conditions"]) & set(reference["conditions"]) - CONTROL_CONDITIONS):
                    fields = {"track": "core", "horizon": horizon, "condition": condition}
                    paired(cohort, reference, first, second, label="clipstral_minus_qwen", left=fields | {"arm": "clipstral"},
                           right=fields | {"arm": "qwen"}, contrasts=contrasts, omissions=omissions)
    return catalogue, binding, coverage, results, contrasts, omissions


def export_csv(path, rows, columns):
    keys = list(dict.fromkeys([*columns, *(key for row in rows for key in row)]))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else value
                          for key, value in row.items()} for row in rows)
    temporary.replace(path)


def cohort_label(row):
    domain, task, unit, population = values(row, ("domain", "global_task", "step_unit", "population"))
    if population == "public_reference":
        return "Astra public replay"
    if domain == "sokoban":
        return "Sokoban · exact target" if "assigned" in (task or "").lower() else "Sokoban · full board"
    return "Craftax · Luna with scripted work" if unit == "decision" else "Craftax · recipe chain"


def name(row):
    model = MODEL_NAMES.get(row["arm"], row["arm"])
    condition = row["condition"]
    return model if condition == OBS else CONDITION_NAMES.get(condition, condition)


def format_value(value, signed=False):
    return "—" if value is None else f"{value:+.3f}" if signed else f"{value:.3f}"


def interval(row):
    low, high = row["ci95_low"], row["ci95_high"]
    return f"[{low:.3f}, {high:.3f}]" if low is not None and high is not None else "—"


def metric_selected(row):
    if row["metric"] in (TEMPORAL, AFTER_PROGRESS, GOAL):
        return True
    variant = row.get("analysis_variant") or ""
    return (row["metric"] == FUTURE and variant == "target_time_matched"
            or row["metric"] == SEMANTIC and variant.startswith("semantic_label:"))


def figures(output, estimates, deltas, complete, fixture):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"svg.hashsalt": "carl-trajectory-geometry", "font.family": "DejaVu Sans",
                         "axes.spines.right": False, "axes.spines.top": False, "axes.labelcolor": "#334355",
                         "xtick.color": "#334355", "ytick.color": "#334355", "font.size": 10})
    generated = []

    def save(figure, stem):
        if fixture:
            figure.text(0.995, 0.003, "Synthetic fixture for renderer QA", ha="right", va="bottom", color="#9c3535")
        for extension, metadata in (("png", {"Software": "CaRL"}), ("svg", {"Date": None})):
            path = output / f"{stem}.{extension}"
            temporary = path.with_suffix(f".tmp.{extension}")
            figure.savefig(temporary, dpi=180, metadata=metadata)
            temporary.replace(path)
            generated.append(path.name)
        plt.close(figure)

    for arm in (*CORE_MODELS, "baselines"):
        model = [r for r in estimates if r["track"] in {"core", "baselines"} and r["arm"] == arm
                 and r["scope"] in {"public_state", "public_state_baselines"}
                 and r["condition"] in (OBS, "symbolic_state", "tfidf") and r["metric"] in (TEMPORAL, FUTURE)
                 and metric_selected(r) and r["estimate"] is not None]
        if not model:
            continue
        groups = list(dict.fromkeys(cohort_label(row) for row in model))
        fig, axes = plt.subplots(len(groups), 2, squeeze=False, figsize=(10.5, 2.5 * len(groups) + 1.55), layout="constrained")
        title = f"{MODEL_NAMES[arm]} and the public-state controls" if arm in MODEL_NAMES else "Public-state controls"
        fig.suptitle(title, fontsize=18, fontweight="bold")
        colours = {OBS: "#15547e", "symbolic_state": "#af623c", "tfidf": "#5c6878"}
        handles = {}
        for i, group in enumerate(groups):
            for j, metric in enumerate((TEMPORAL, FUTURE)):
                ax = axes[i, j]
                block = [row for row in model if cohort_label(row) == group and row["metric"] == metric]
                if i == 0:
                    ax.set_title(METRIC_NAMES[metric], loc="left", fontsize=11, fontweight="bold")
                if j == 0:
                    ax.set_ylabel(group, fontsize=9)
                for condition, colour in colours.items():
                    line = sorted((row for row in block if row["condition"] == condition), key=lambda r: r["horizon"])
                    if not line:
                        continue
                    x = [HORIZONS.index(r["horizon"]) for r in line]
                    point = [r["estimate"] for r in line]
                    ref, = ax.plot(x, point, marker="o", markersize=4, color=colour, linewidth=1.5,
                                   label=MODEL_NAMES[arm] if condition == OBS else CONDITION_NAMES[condition])
                    handles.setdefault(condition, ref)
                    if condition == OBS or arm == "baselines":
                        for position, row in zip(x, line, strict=True):
                            if row["ci95_low"] is not None:
                                ax.vlines(position, row["ci95_low"], row["ci95_high"], alpha=.3, color=colour, linewidth=3)
                        if metric == FUTURE and any(r["chance"] is not None for r in line):
                            chance, = ax.plot(x, [r["chance"] for r in line], color="#73826d", linestyle=":", linewidth=1.4,
                                              label="Uniform chance")
                            handles.setdefault("chance", chance)
                ax.set_xticks(range(len(HORIZONS)), HORIZONS)
                ax.set_ylim((-1.02, 1.02) if metric == TEMPORAL else (-.02, 1.02))
                ax.tick_params(length=0)
                ax.grid(axis="y", color="#e4e9ec", linewidth=.8)
                ax.set_axisbelow(True)
                if i == len(groups) - 1:
                    ax.set_xlabel("Causal window length in cohort step units")
        fig.legend(handles=list(handles.values()), loc="outside lower center", ncol=len(handles), frameon=False)
        save(fig, f"full_space_{arm}")

    def plot_effects(comparisons, title, stem):
        if not comparisons:
            return
        groups = list(dict.fromkeys(cohort_label(row) for row in comparisons))
        fig, axes = plt.subplots(1, 2, figsize=(11, min(12, max(4.5, len(comparisons) * .10 + 3))), layout="constrained")
        fig.suptitle(title, fontsize=17, fontweight="bold")
        for ax, metric in zip(axes, (TEMPORAL, FUTURE), strict=True):
            lines = sorted((r for r in comparisons if r["metric"] == metric), key=lambda r: (groups.index(cohort_label(r)), r["arm"], r["reference_condition"]))
            for y, row in enumerate(reversed(lines)):
                point = row["delta"]
                colour = "#1c6892" if point >= 0 else "#ae593d"
                if row["ci95_low"] is not None:
                    ax.hlines(y, row["ci95_low"], row["ci95_high"], color=colour, linewidth=1.5)
                ax.scatter(point, y, color=colour, s=22, zorder=4)
            ax.axvline(0, color="#7b8896", lw=1, linestyle="--")
            ax.set_title(METRIC_NAMES[metric], fontsize=11, fontweight="bold")
            ax.set_yticks(range(len(lines)), [f"{cohort_label(r)}\n{name(r)} − "
                          f"{MODEL_NAMES.get(r['reference_arm'], r['reference_arm']) if r['comparison'] == 'clipstral_minus_qwen' else CONDITION_NAMES[r['reference_condition']]}"
                          f" · n={r['paired_episodes']}" + (f" · {MODEL_NAMES[r['arm']]}" if r["condition"] != OBS else "")
                          for r in reversed(lines)], fontsize=7.5)
            ax.tick_params(length=0)
            ax.set_xlabel("Paired difference (left minus reference)")
            ax.grid(axis="x", color="#e4e9ec", linewidth=.8)
            ax.set_axisbelow(True)
        if not complete:
            fig.text(0.5, 0, "Available matched comparisons from completed arms", ha="center", fontsize=8)
        save(fig, stem)

    points = [r for r in deltas if r["track"] == "core" and r["horizon"] == 1 and r["delta"] is not None
              and r["metric"] in (TEMPORAL, FUTURE) and metric_selected(r)]
    controls = [r for r in points if r["scope"] == "public_state" and r["condition"] == OBS
                and (r["comparison"] == "clipstral_minus_qwen" or r["reference_condition"] in CONTROL_CONDITIONS)]
    plot_effects(controls, "Episode-paired effects at one observation", "paired_against_controls")
    conditioned = [r for r in points if r["scope"] == "intent_control" and r["comparison"] == "conditioning_or_control"
                   and "shuffled" in r["reference_condition"]]
    plot_effects(conditioned, "Actual versus shuffled instructions", "actual_vs_shuffled")
    return generated


def format_report(summary, coverage, estimates, deltas):
    fixture = summary["fixture"]
    current = "Synthetic renderer fixture" if fixture else "Trajectory embedding geometry"
    binding = summary["core_pairing"]
    lines = [f"# {current}", "", f"Comparison status `{binding}`. The report uses local full-space distances and recorded episode coverage.",
             "", "| Track | Arm | Status | Loaded cells | Selected anchors | Local inference seconds |", "| --- | --- | --- | ---: | ---: | ---: |"]
    for run in summary["runs"]:
        count = sum(cell["status"] == "loaded" for cell in run.get("metric_cells", []))
        elapsed = run.get("local_inference_timing", {}).get("elapsed_seconds")
        lines.append(f"| {run['track']} | {MODEL_NAMES.get(run['arm'], run['arm'])} | `{run['status']}` | {count} | "
                     f"{run.get('anchors', '—')} | {format_value(elapsed)} |")
    lines += ["", "Public Astra is a single episode. Native recipe, full-game decision and Sokoban primitive cohorts keep their own denominators. "
              "Percentile intervals use independent episode bootstrap. Intervals are blank where fewer than two episodes contributed.", "",
              "The nonoverlapping temporal statistic compares step gaps with full-space cosine distances. Next-anchor Hit@1 uses a time-matched gallery, "
              "excluding overlapping history windows. A horizon can change which anchors and episodes are eligible. An observed goal reference still uses "
              "the supplied box-distance lower bound or Craftax progress proxy when that is the declared distance type.", ""]
    if estimates:
        lines += ["## Full-space controls at k = 1", "",
                  "| Cohort | Matched run | Method | Statistic | Estimate | 95% interval | Measured episodes | Matched anchors | Pairs or queries in measured episodes | Uniform chance |",
                  "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for row in estimates:
            if (row["track"] in {"core", "baselines"} and row["scope"] in {"public_state", "public_state_baselines"} and row["horizon"] == 1
                    and row["condition"] in (OBS, "symbolic_state", "tfidf") and metric_selected(row)
                    and row["metric"] in (TEMPORAL, FUTURE) and row["estimate"] is not None):
                arm = MODEL_NAMES.get(row["arm"], "Independent controls")
                lines.append(f"| {cohort_label(row)} | {arm} | {name(row)} | {METRIC_NAMES[row['metric']]} | {format_value(row['estimate'])} | "
                             f"{interval(row)} | {row['measured_episodes']}/{row['episodes']} | {row['matched_anchors']} | {row['denominator_measured']} | {format_value(row['chance'])} |")
        lines.append("")
    directional = [r for r in deltas if r["track"] == "core" and r["horizon"] == 1 and metric_selected(r)
                   and r["delta"] is not None and r["scope"] in ("public_state", "intent_control")
                   and (r["comparison"] == "clipstral_minus_qwen" and r["condition"] == OBS or r["condition"] in (
                       "observation_with_instruction", "observation_with_rules", "observation_with_task"))]
    if directional:
        positive = sorted((r for r in directional if r["delta"] > 0), key=lambda r: r["delta"], reverse=True)[:5]
        negative = sorted((r for r in directional if r["delta"] < 0), key=lambda r: r["delta"])[:5]
        extremes = [*positive, *negative]
        if not extremes:
            extremes = directional[:5]
        lines += ["## Signed episode-paired contrasts", "",
                  "Largest positive and negative changes among the listed k = 1 text comparisons. This is a descriptive selection across metrics. "
                  "The full export keeps every comparison, including missing pairs.", "",
                  "| Cohort | Arm | Metric | Left minus reference | Change | 95% interval | Episodes | Pairs or queries per arm |",
                  "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |"]
        for row in extremes:
            left = CONDITION_NAMES.get(row["condition"], row["condition"])
            reference = CONDITION_NAMES.get(row["reference_condition"], row["reference_condition"])
            pair = f"{MODEL_NAMES[row['arm']]} − {MODEL_NAMES[row['reference_arm']]}" if row["comparison"] == "clipstral_minus_qwen" else f"{left} − {reference}"
            lines.append(f"| {cohort_label(row)} | {MODEL_NAMES.get(row['arm'], row['arm'])} | {METRIC_NAMES[row['metric']]} | {pair} | "
                         f"{format_value(row['delta'], signed=True)} | {interval(row)} | {row['paired_episodes']}/{row['assigned_episodes']} | {row['denominator_each']} |")
        lines.append("")
    optional = [r for r in deltas if r["track"] not in {"core", "baselines"} and r["horizon"] == 1 and metric_selected(r)
                and r["metric"] in (TEMPORAL, FUTURE) and r["delta"] is not None]
    if optional:
        lines += ["## Optional input and visual tracks", "",
                  "These paired differences use the anchors from the listed track. Text–image fusion combines independently encoded representations.", "",
                  "| Track | Cohort | Statistic | Left minus reference | Change | 95% interval | Episodes | Pairs or queries per arm |",
                  "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |"]
        for row in optional:
            left = CONDITION_NAMES.get(row["condition"], row["condition"])
            reference = CONDITION_NAMES.get(row["reference_condition"], row["reference_condition"])
            lines.append(f"| {row['track']} | {cohort_label(row)} | {METRIC_NAMES[row['metric']]} | {left} − {reference} | "
                         f"{format_value(row['delta'], signed=True)} | {interval(row)} | {row['paired_episodes']}/{row['assigned_episodes']} | {row['denominator_each']} |")
        lines.append("")
    control_deltas = [r for r in deltas if r["track"] == "baselines" and r["horizon"] == 1 and metric_selected(r)
                      and r["metric"] in (TEMPORAL, FUTURE) and r["delta"] is not None]
    if control_deltas:
        lines += ["## Standalone control contrast", "", "Character TF-IDF minus public-symbolic-state matching at one observation.", "",
                  "| Cohort | Statistic | Difference | 95% interval | Paired episodes | Pairs or queries per control |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"]
        for row in control_deltas:
            lines.append(f"| {cohort_label(row)} | {METRIC_NAMES[row['metric']]} | {format_value(row['delta'], signed=True)} | "
                         f"{interval(row)} | {row['paired_episodes']}/{row['assigned_episodes']} | {row['denominator_each']} |")
        lines.append("")
    if summary["figures"]:
        lines += ["## Figures", "", *[f"- [{file}]({file})" for file in summary["figures"] if file.endswith(".svg")], ""]
    lost = sum(row["status"] != "compared" for row in coverage)
    lines += ["## Coverage and provenance", "", f"Measured input families yielded {len(coverage)} scope–cohort cells. {lost} had no matched anchors. "
              f"A further {summary['cross_arm_exclusions']} attempted pairings failed the common-anchor or sampling check. "
              "Unmeasured rows use empty estimates in the CSV files. Semantic metrics for stated intent are separate from observed effects. "
              "Visual and mechanics branches remain separate tracks in the results.", "",
              "[Source digests](summary.json) · [Coverage CSV](coverage.csv) · [Metric CSV](metrics.csv) · [Paired contrast CSV](paired_deltas.csv) · [Excluded pairs](omissions.csv)",
              "", "## Reproduce the report", "", "```bash", "source analysis/craftax-hindsight/scale-10k/env.sh",
              f"CARL_CAMPAIGN_MAX_USD=0 {summary['reproduce']}", "```", ""]
    return "\n".join(lines)


def blog_draft(summary, estimates, contrasts):
    if summary["fixture"] or not estimates:
        return None
    primary = [r for r in estimates if r["track"] == "core" and r["horizon"] == 1 and r["scope"] == "public_state"
               and r["condition"] == OBS and r["metric"] == TEMPORAL and r["estimate"] is not None]
    if not primary:
        return None
    effects = [r for r in contrasts if r["track"] == "core" and r["horizon"] == 1 and r["scope"] == "public_state"
               and r["condition"] == OBS and r["metric"] == TEMPORAL and r["reference_condition"] in CONTROL_CONDITIONS
               and r["delta"] is not None]
    paragraphs = ["# What the embeddings retain from a game trajectory", "",
                  "We embedded public positions from Sokoban and Craftax locally. For each encoder, we compared the same causal windows "
                  "against public state features and character TF-IDF. We measured distance in the original vector space. The projection is a way to inspect individual traces.", ""]
    for row in primary:
        paragraphs.extend([f"In **{cohort_label(row)}**, {name(row)}'s nonoverlapping temporal correlation at a one-observation window was "
                           f"**{format_value(row['estimate'])}**, from {row['denominator_measured']} evaluated anchor pairs across {row['measured_episodes']} episodes.", ""])
    for sign, phrase in ((-1, "lower"), (1, "higher")):
        candidates = [r for r in effects if sign * r["delta"] > 0]
        if candidates:
            r = max(candidates, key=lambda row: sign * row["delta"])
            paragraphs += [f"One {phrase} result against a public-state control was {name(r)} on {cohort_label(r)}. "
                           f"The episode-paired difference against {CONDITION_NAMES[r['reference_condition']]} was {format_value(r['delta'], signed=True)} "
                           f"across {r['paired_episodes']} paired episodes.", ""]
    paragraphs += ["Astra contributes one public episode, so its points describe that run. The local recipe and Luna-with-scripted-work results "
                   "remain separate. These tests describe representations and retrieval within an observed corpus. They provide no planner success or cost comparison.",
                   "", "[Full-space report](REPORT.md) · [Data and matching audit](summary.json)", ""]
    return "\n".join(paragraphs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, default=STUDY / "runs/paired_core")
    parser.add_argument("--core-input", type=Path, default=STUDY / "corpus/archive-v2/records.jsonl")
    parser.add_argument("--output", type=Path, default=STUDY / "report")
    parser.add_argument("--extra", action="append", default=[], metavar="NAME=RUN_DIRECTORY")
    parser.add_argument("--fixture", action="store_true", help="produce only a marked QA report beneath /tmp")
    args = parser.parse_args()
    if os.environ.get("CARL_CAMPAIGN_MAX_USD") != "0":
        parser.error("The report requires CARL_CAMPAIGN_MAX_USD=0")
    if args.fixture and not args.output.resolve().is_relative_to(Path("/tmp")):
        parser.error("Fixture reports must be confined to /tmp")
    if args.fixture and not args.core.resolve().is_relative_to(Path("/tmp")):
        parser.error("Fixture inputs must be confined to /tmp")
    args.output.mkdir(parents=True, exist_ok=True)
    catalogue, pairing, coverage, estimates, contrasts, omissions = collect(args)
    charts = figures(args.output, estimates, contrasts, pairing == "matched_frozen_inputs", args.fixture)
    flags = ["--core", str(args.core), "--core-input", str(args.core_input), "--output", str(args.output)]
    for spec in args.extra:
        flags.extend(("--extra", spec))
    if args.fixture:
        flags.append("--fixture")
    summary = {"schema": 1, "fixture": args.fixture, "core_pairing": pairing, "runs": list(catalogue.values()),
               "figures": charts, "coverage_cells": len(coverage), "metric_rows": len(estimates), "contrasts": len(contrasts),
               "measured_contrasts": sum(r["status"] == "measured" for r in contrasts), "cross_arm_exclusions": len(omissions),
               "report_source_sha256": sha(Path(__file__)), "external_model_calls": 0,
               "reproduce": shlex.join(["uv", "run", "--locked", "--offline", "--no-sync", "python", "-m",
                                        "scripts.report_trajectory_geometry", *flags])}
    for filename, rows, columns in (("coverage.csv", coverage, GROUP_KEYS), ("metrics.csv", estimates, (*GROUP_KEYS, *METRIC_KEYS)),
                                    ("paired_deltas.csv", contrasts, (*GROUP_KEYS, *METRIC_KEYS)), ("omissions.csv", omissions, ("reason",))):
        export_csv(args.output / filename, rows, ("track", "arm", "horizon", *columns))
    atomic(args.output / "summary.json", json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    atomic(args.output / "REPORT.md", format_report(summary, coverage, estimates, contrasts))
    blog = blog_draft(summary, estimates, contrasts)
    if blog:
        atomic(args.output / "BLOG_DRAFT.md", blog)
    print(json.dumps({key: summary[key] for key in ("fixture", "core_pairing", "coverage_cells", "metric_rows", "measured_contrasts", "figures")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
