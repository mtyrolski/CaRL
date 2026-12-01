"""One shared PCA and local visual evidence for each trajectory encoder."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
from filelock import FileLock

from .encoder import write_json

TIME_COLOURS = ("#407cc3", "#398fa0", "#548864", "#b07823")
CONDITION_NAMES = {
    "observation_text": "Observation",
    "observation_with_task": "Observation + task",
    "observation_with_rules": "Observation + rules",
    "observation_with_instruction": "Observation + intent",
    "observation_with_rules_and_instruction": "Observation + rules + intent",
    "observation_with_shuffled_instruction": "Observation + shuffled intent",
    "observation_with_rules_and_shuffled_instruction": "Observation + rules + shuffled intent",
    "instruction_text": "Intent only",
    "image": "Image",
    "image_rules_fusion": "Image + rules",
    "image_instruction_fusion": "Image + intent",
    "image_shuffled_instruction_fusion": "Image + shuffled intent",
    "tfidf": "TF–IDF",
    "symbolic_state": "Symbolic state",
}
PANEL_PRIORITY = (
    "observation_text", "observation_with_instruction", "observation_with_shuffled_instruction",
    "observation_with_rules_and_instruction", "observation_with_task", "observation_with_rules", "instruction_text",
)
CSV_FIELDS = (
    "model", "horizon", "domain", "episode", "record_id", "condition", "modality", "step", "step_unit",
    "tick", "relative_time", "window_start_step", "history_length", "valid_vector", "pc1", "pc2", "progress",
    "goal_distance", "goal_distance_kind", "intent_boundary", "actual_label", "intent_label", "episode_outcome",
    "goal_observed", "achievements",
)


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
        value = float(value)
        if math.isfinite(value):
            return value
    return None


def _label(value: Any) -> str | None:
    # These are names or deliberately short categorical fields in the archive.
    return value[:160] if isinstance(value, str) and value else None


def _flag(value: Any) -> bool | None:
    return bool(value) if isinstance(value, (bool, np.bool_)) else None


def _point(row: dict, horizon: int) -> dict:
    fields = ("record_id", "domain", "trajectory_id", "condition")
    if any(not isinstance(row.get(key), str) or not row[key] for key in fields):
        raise ValueError(f"Every trajectory row needs non-empty fields {fields}")
    step = _number(row.get("step"))
    if step is None or step < 0:
        raise ValueError("Every trajectory anchor needs a finite, non-negative step")
    meta = row.get("metadata", {})
    if not isinstance(meta, dict):
        raise ValueError("Trajectory metadata must be an object")
    start = _number(meta.get("window_start_step", step if horizon == 1 else None))
    history = _number(meta.get("history_length", horizon))
    if history != horizon or (start is not None and not 0 <= start <= step):
        raise ValueError("Causal history metadata disagrees with the supplied horizon")
    achievements = meta.get("new_achievements", ())
    if not isinstance(achievements, (list, tuple)):
        achievements = ()
    return {
        "horizon": horizon, "domain": row["domain"], "episode": row["trajectory_id"], "record_id": row["record_id"],
        "condition": row["condition"], "modality": _label(row.get("modality")) or "text", "step": step,
        "step_unit": _label(meta.get("step_unit")), "tick": _number(meta.get("tick")),
        "window_start_step": start, "history_length": horizon, "progress": _number(meta.get("progress")),
        "goal_distance": _number(meta.get("goal_distance")), "goal_distance_kind": _label(meta.get("goal_distance_kind")),
        "intent_boundary": _flag(meta.get("intent_boundary")),
        "actual_label": _label(meta.get("actual_label")) or _label(meta.get("semantic_label")),
        "intent_label": _label(meta.get("semantic_intent_label")), "episode_outcome": _label(meta.get("episode_outcome")),
        "goal_observed": _flag(meta.get("goal_observed")),
        "achievements": [item for value in achievements if (item := _label(value))],
        "anchor": meta.get("anchor") is True or row["trajectory_id"] == "__rules__",
    }


def _normalise(embeddings: np.ndarray, count: int, dimension: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(embeddings, dtype=np.float32)
    if values.shape != (count, dimension):
        raise ValueError("Each horizon must have one row per vector in the same model space")
    with np.errstate(over="ignore", invalid="ignore"):
        norms = np.linalg.norm(values, axis=1)
        valid = np.isfinite(norms) & (norms > 1e-12)
        unit = np.divide(values, norms[:, None], out=np.zeros_like(values), where=valid[:, None])
    return unit, valid


def _basis(training: np.ndarray) -> dict[str, np.ndarray]:
    from sklearn.utils.extmath import randomized_svd

    if not len(training):
        raise ValueError("At least one valid k=1 trajectory vector is needed to fit the shared PCA")
    mean = training.mean(axis=0)
    centred = training - mean
    total = float(np.einsum("ij,ij->", centred, centred, dtype=np.float64))
    components = np.zeros((2, training.shape[1]), dtype=np.float32)
    variance = np.zeros(2, dtype=np.float64)
    ratio = np.zeros(2, dtype=np.float64)
    if len(training) > 1 and total > 1e-24:
        rank = min(2, *centred.shape)
        _, _, vectors = randomized_svd(centred, n_components=rank, n_iter=7, random_state=0)
        components[:rank] = vectors
        for component in components[:rank]:
            if component[np.argmax(np.abs(component))] < 0:
                component *= -1
        projected = centred @ components.T
        sums = np.einsum("ij,ij->j", projected, projected, dtype=np.float64)
        variance = sums / (len(training) - 1)
        ratio = sums / total
    return {"mean": mean, "components": components, "explained_variance": variance, "explained_variance_ratio": ratio}


def _project(windows: Mapping[int, tuple[np.ndarray, Sequence[dict]]]) -> tuple[list[dict], dict, dict]:
    from threadpoolctl import threadpool_limits

    if 1 not in windows or any(not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1 for horizon in windows):
        raise ValueError("Supply positive integer horizons including k=1")
    first = np.asarray(windows[1][0])
    if first.ndim != 2 or not first.shape[1]:
        raise ValueError("The k=1 embedding matrix must have a positive feature dimension")
    points, saved, counts = [], {}, {}
    with threadpool_limits(limits=2, user_api="blas"):
        for horizon, (embeddings, rows) in sorted(windows.items()):
            unit, valid = _normalise(embeddings, len(rows), first.shape[1])
            window_points = [_point(row, horizon) for row in rows]
            if horizon == 1:
                fit = valid & np.asarray([not point["anchor"] for point in window_points], dtype=bool)
                saved = _basis(unit[fit])
                saved["fit_mask_k1"] = fit
            coords = (unit - saved["mean"]) @ saved["components"].T
            coords[~valid] = np.nan
            saved[f"coordinates_k{horizon}"] = coords
            saved[f"valid_mask_k{horizon}"] = valid
            counts[horizon] = {"rows": len(rows), "valid": int(valid.sum())}
            for point, xy, ok in zip(window_points, coords, valid, strict=True):
                point |= {"valid_vector": bool(ok), "pc1": float(xy[0]) if ok else None, "pc2": float(xy[1]) if ok else None}
            points.extend(window_points)

    bounds = defaultdict(list)
    for point in points:
        if not point["anchor"]:
            bounds[point["domain"], point["episode"]].append(point["step"])
    spans = {key: (min(steps), max(steps)) for key, steps in bounds.items()}
    for point in points:
        start, end = spans.get((point["domain"], point["episode"]), (point["step"], point["step"]))
        point["relative_time"] = (point["step"] - start) / (end - start) if end > start else 0.0
    return points, saved, counts


def _condition_name(condition: str) -> str:
    return CONDITION_NAMES.get(condition, condition.replace("_", " ").capitalize())


def _domain_name(domain: str) -> str:
    return domain.replace("_", " ").capitalize()


def _axis_limits(points: Sequence[dict]) -> list[list[float]]:
    values = np.array([[point["pc1"], point["pc2"]] for point in points], dtype=float)
    lower, upper = values.min(axis=0), values.max(axis=0)
    span = upper - lower
    padding = np.maximum(0.08 * span, 0.012 * max(float(max(span)), 0.1))
    return np.column_stack((lower - padding, upper + padding)).tolist()


def _markers(rows: list[dict], chronological: bool) -> list[dict]:
    previous, seen_goal = None, False
    result = []
    for point in rows:
        progress = False
        if previous is not None:
            if point["progress"] is not None and previous["progress"] is not None:
                progress = point["progress"] > previous["progress"]
            elif (point["goal_distance"] is not None and previous["goal_distance"] is not None
                  and point["goal_distance_kind"] == previous["goal_distance_kind"]):
                progress = point["goal_distance"] < previous["goal_distance"]
        goal = point["goal_observed"] is True and not seen_goal
        seen_goal = seen_goal or goal
        result.append(point | {"progress_marker": progress, "achievement_marker": goal or bool(point["achievements"])})
        previous = point if chronological else None
    return result


def _group_paths(points: Sequence[dict]) -> list[dict]:
    paths = defaultdict(list)
    for point in points:
        if point["valid_vector"] and not point["anchor"]:
            paths[point["domain"], point["episode"], point["condition"], point["horizon"]].append(point)
    groups = []
    for (domain, episode, condition, horizon), rows in sorted(paths.items()):
        rows.sort(key=lambda point: (point["step"], point["record_id"]))
        chronological = len({point["step"] for point in rows}) == len(rows)
        groups.append({"domain": domain, "episode": episode, "condition": condition, "horizon": horizon,
                       "chronological": chronological, "points": _markers(rows, chronological)})
    return groups


def _match_group(group: dict, ids: set[str]) -> dict:
    points = [point for point in group["points"] if point["record_id"] in ids]
    return group | {"points": _markers(points, group["chronological"])}


def _figure_groups(groups: list[dict], domain: str) -> list[list[dict]]:
    by_episode = defaultdict(dict)
    for group in groups:
        if group["domain"] == domain:
            by_episode[group["episode"]][group["condition"], group["horizon"]] = group

    def support(items: dict) -> int:
        return max((len(group["points"]) for (_, k), group in items.items() if k == 1), default=0)

    # Order by observation coverage. Outcomes play no part in choosing a figure.
    _, trajectories = min(by_episode.items(), key=lambda item: (-support(item[1]), item[0]))
    available = {condition for condition, horizon in trajectories if horizon == 1}
    preferred = [condition for condition in PANEL_PRIORITY if condition in available]
    conditions = (preferred or sorted(available))[:3]
    if not conditions:
        return []

    for horizon in sorted({horizon for _, horizon in trajectories if horizon > 1}, reverse=True):
        if not all((name, horizon) in trajectories for name in conditions):
            continue
        panels = [[trajectories[name, k] for name in conditions] for k in (1, horizon)]
        ids = set.intersection(*({point["record_id"] for point in group["points"]} for line in panels for group in line))
        if len(ids) >= 2:
            return [[_match_group(group, ids) for group in line] for line in panels]
    panels = [trajectories[name, 1] for name in conditions]
    intersection = set.intersection(*({point["record_id"] for point in group["points"]} for group in panels))
    if not intersection:
        return [[panels[0]]]
    return [[_match_group(group, intersection) for group in panels]]


def _draw_path(ax, group: dict, colourmap) -> None:
    from matplotlib.collections import LineCollection

    points = group["points"]
    xy = np.asarray([[point["pc1"], point["pc2"]] for point in points])
    time = np.asarray([point["relative_time"] for point in points])
    if group["chronological"] and len(xy) > 1:
        segments = np.stack((xy[:-1], xy[1:]), axis=1)
        ax.add_collection(LineCollection(segments, colors=colourmap((time[:-1] + time[1:]) / 2), linewidths=1.25, alpha=0.77))
        for index in np.unique(np.linspace(0, len(segments) - 1, min(9, len(segments)), dtype=int)):
            a, b = segments[index]
            if np.linalg.norm(b - a) > 1e-7:
                ax.annotate("", xy=a + 0.70 * (b - a), xytext=a + 0.22 * (b - a),
                            arrowprops={"arrowstyle": "-|>", "lw": 1.15, "color": colourmap(time[index]), "mutation_scale": 9})
    ax.scatter(*xy.T, c=colourmap(time), s=19 if len(xy) < 70 else 12, edgecolors="white", linewidths=0.25, zorder=3)
    for field, marker, colour, size in (
        ("progress_marker", "^", "#a55817", 49), ("intent_boundary", "D", "#6757a3", 42), ("achievement_marker", "*", "#146254", 118),
    ):
        indices = [index for index, point in enumerate(points) if point[field]]
        if indices:
            ax.scatter(*xy[indices].T, marker=marker, s=size, facecolors="none", edgecolors=colour, linewidths=1.05, zorder=4)


def _figures(model_name: str, groups: list[dict], ratio: np.ndarray, output: Path) -> dict:
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    result = {}
    colourmap = LinearSegmentedColormap.from_list("trajectory_time", TIME_COLOURS)
    for domain in sorted({group["domain"] for group in groups}):
        panels = _figure_groups(groups, domain)
        if not panels:
            continue
        rows, columns = len(panels), len(panels[0])
        fig = Figure(figsize=(max(5.1, 3.65 * columns + 0.85), 2.50 * rows + 1.22), facecolor="white")
        FigureCanvasAgg(fig)
        axes = fig.subplots(rows, columns, squeeze=False, sharex=True, sharey=True)
        fig.subplots_adjust(left=0.13 if columns == 1 else 0.09, right=0.88, top=0.76 if rows == 1 else 0.86,
                            bottom=0.20 if rows == 1 else 0.15, hspace=0.32, wspace=0.26)
        fig.text(0.06, 0.96, f"{_domain_name(domain)} trajectory geometry", fontsize=18, fontweight="bold", color="#1a2934", va="top", parse_math=False)
        episode = panels[0][0]["episode"]
        display_episode = episode if len(episode) <= 68 else f"{episode[:40]}…{episode[-16:]}"
        matched = len(panels[0][0]["points"])
        fig.text(0.06, 0.87 if rows == 1 else 0.91, f"{model_name} · {display_episode} · {matched:,} matched anchors · PCA fitted at k=1",
                 fontsize=9, color="#445667", va="top", parse_math=False)
        limits = _axis_limits([point for line in panels for panel in line for point in panel["points"]])
        for line in range(rows):
            for column in range(columns):
                ax, group = axes[line, column], panels[line][column]
                _draw_path(ax, group, colourmap)
                ax.set_title(f"{_condition_name(group['condition'])} · k={group['horizon']}", fontsize=9, fontweight="bold", pad=9, parse_math=False)
                ax.set(xlim=limits[0], ylim=limits[1], aspect="equal", facecolor="#f8fafc")
                ax.locator_params(nbins=4)
                ax.grid(color="#dfe7ef", linewidth=0.7)
                ax.tick_params(labelsize=8, length=3, colors="#4c6070")
                for spine in ax.spines.values():
                    spine.set_color("#ced9e1")
                if column == 0:
                    ax.set_ylabel(f"PC2 · {ratio[1]:.1%}", fontsize=9)
                if line == rows - 1:
                    ax.set_xlabel(f"PC1 · {ratio[0]:.1%}", fontsize=9)

        bar = fig.colorbar(ScalarMappable(norm=Normalize(0.0, 1.0), cmap=colourmap), ax=axes, fraction=0.031, pad=0.034, shrink=0.74)
        bar.set_ticks([0.0, 1.0], labels=["Early", "Late"])
        bar.ax.tick_params(labelsize=8, length=0)
        bar.outline.set_edgecolor("#879ca7")
        bar.outline.set_linewidth(0.6)
        handles = [Line2D([], [], linestyle="none", marker=marker, markerfacecolor="none", markeredgecolor=colour, label=label)
                   for marker, colour, label in (("^", "#a55817", "Progress improved"), ("D", "#6757a3", "Intent boundary"),
                                                 ("*", "#146254", "Achievement / observed goal"))]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.50, 0.025), ncol=3, frameon=False, fontsize=8)
        stem = re.sub(r"[^a-z0-9]+", "-", domain.lower()).strip("-") or "domain"
        assets = {suffix: output / f"{stem}.trajectories.{suffix}" for suffix in ("svg", "png")}
        for suffix, target in assets.items():
            with NamedTemporaryFile(dir=output, suffix=f".{suffix}", delete=False) as handle:
                temp = Path(handle.name)
            try:
                metadata = {"Creator": "CaRL trajectory geometry", "Date": None} if suffix == "svg" else {"Software": "CaRL trajectory geometry"}
                with rc_context({"svg.hashsalt": "carl-geometry", "svg.fonttype": "none", "text.usetex": False}):
                    fig.savefig(temp, format=suffix, dpi=220, metadata=metadata)
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
        fig.clear()
        result[domain] = {**assets, "episode": episode, "conditions": [panel["condition"] for panel in panels[0]],
                          "horizons": [line[0]["horizon"] for line in panels], "matched_anchors": matched}
    return result


def _write_tables(output: Path, model_name: str, points: list[dict], basis: dict[str, np.ndarray]) -> tuple[Path, Path]:
    coordinates, basis_path = output / "coordinates.csv", output / "pca.npz"
    with NamedTemporaryFile(mode="w", dir=output, encoding="utf-8", newline="", delete=False) as target:
        temporary = Path(target.name)
        try:
            writer = csv.DictWriter(target, fieldnames=CSV_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(point | {"model": model_name, "achievements": " · ".join(point["achievements"])} for point in points)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(coordinates)
    with NamedTemporaryFile(dir=output, suffix=".npz", delete=False) as target:
        temporary = Path(target.name)
        try:
            np.savez_compressed(target, **basis)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(basis_path)
    return coordinates, basis_path


def _write_explorer(output: Path) -> Path:
    template = Path(__file__).with_name("geometry_explorer.html").read_text(encoding="utf-8")
    models = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((output / "models").glob("*/explorer.json"))]
    payload = json.dumps({"models": models, "time_colours": TIME_COLOURS}, ensure_ascii=True, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    path = output / "index.html"
    with NamedTemporaryFile(mode="w", dir=output, encoding="utf-8", delete=False) as target:
        temporary = Path(target.name)
        target.write(template.replace("@@GEOMETRY_DATA@@", payload))
    temporary.replace(path)
    return path


def render_geometry(model_name: str, windows: Mapping[int, tuple[np.ndarray, Sequence[dict]]], output_dir: Path) -> dict:
    """Publish CSV, PCA, figures and a self-contained explorer for aligned windows.

    Models in the same output directory share the explorer, while their PCA fits
    and coordinate systems remain independent. PCA is a visual projection only.
    """
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Supply a non-empty public model name")
    output_dir = Path(output_dir)
    base = re.sub(r"[^a-z0-9]+", "-", model_name.lower()).strip("-")[:48] or "model"
    slug = base + "-" + hashlib.sha256(model_name.encode()).hexdigest()[:8]
    output = output_dir / "models" / slug
    output.mkdir(parents=True, exist_ok=True)
    points, basis, counts = _project(windows)
    groups = _group_paths(points)
    ratio = basis["explained_variance_ratio"]
    limits = _axis_limits([point for group in groups for point in group["points"]])
    with FileLock(output_dir / ".geometry.lock", timeout=30):
        coordinates, basis_path = _write_tables(output, model_name, points, basis)
        figures = _figures(model_name, groups, ratio, output)
        manifest_figures = {domain: figure | {key: figure[key].name for key in ("svg", "png")} for domain, figure in figures.items()}
        manifest = output / "manifest.json"
        write_json(manifest, {"model": model_name, "horizons": counts, "fit_horizon": 1, "fit_rows": int(basis["fit_mask_k1"].sum()),
                              "method": "L2 normalisation, float32 centred randomised SVD with seed 0, two components",
                              "pca_explained_variance_ratio": ratio.tolist(), "axis_limits_all_horizons": limits,
                              "coordinates": coordinates.name, "pca": basis_path.name, "figures": manifest_figures})
        write_json(output / "explorer.json", {"id": slug, "name": model_name, "ratio": ratio.tolist(), "limits": limits,
                   "groups": groups, "conditions": {group["condition"]: _condition_name(group["condition"]) for group in groups},
                   "figures": {domain: {key: figure[key].relative_to(output_dir).as_posix() for key in ("svg", "png")} for domain, figure in figures.items()},
                   "coordinates": coordinates.relative_to(output_dir).as_posix(), "basis": basis_path.relative_to(output_dir).as_posix()})
        explorer = _write_explorer(output_dir)
    return {"explorer": explorer, "coordinates": coordinates, "basis": basis_path, "figures": figures, "manifest": manifest}
