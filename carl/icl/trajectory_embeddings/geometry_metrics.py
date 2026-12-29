"""Matched full-space trajectory metrics on supplied, locally encoded vectors."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from carl.icl.trajectory_embeddings.analysis import _pairs, _ranks, _rng, _spearman

_NEAR = 1e-7
_NEIGHBOURS = (1, 5)
_MATCH_FIELDS = ("global_task", "goal_distance", "goal_distance_kind", "goal_observed", "progress", "semantic_label",
                 "semantic_intent_label", "retrieval_index_eligible", "split", "episode_outcome", "source", "step_unit",
                 "history_length", "window_start_step")
_OBSERVED_GOAL_KINDS = {"observed_goal", "observed_goal_distance", "observed_remaining_actions",
                        "observed_remaining_steps", "exact_remaining_actions_to_observed_goal",
                        "remaining_actions_to_first_hit", "remaining_steps_to_first_hit"}


@dataclass(frozen=True)
class GeometryScope:
    """Compare only records available in every listed condition of a declared slice."""

    name: str
    conditions: tuple[str, ...]
    baseline: str | None = None
    domain: str | None = None
    split: str | None = None
    source: str | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.conditions or len(set(self.conditions)) != len(self.conditions):
            raise ValueError("A scope needs a name and distinct conditions")
        if self.baseline is not None and self.baseline not in self.conditions:
            raise ValueError("Declare the baseline among the matched conditions")


def _label(value: Any) -> str | None:
    if value is None or value == "":
        return None
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _numeric(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else math.nan


def _integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _source(meta: dict) -> str | None:
    value = meta.get("source")
    return _label(value.get("path") if isinstance(value, dict) else value)


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if len(values) else None


def _unit_vectors(embeddings: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(embeddings, dtype=np.float32)
    if values.ndim != 2 or not count or len(values) != count or values.shape[1] == 0:
        raise ValueError("Supply one embedding vector per nonempty record row")
    norms = np.sqrt(np.einsum("ij,ij->i", values, values))
    valid = np.isfinite(norms) & (norms > 1e-12)
    unit = np.zeros_like(values)
    np.divide(values, norms[:, None], out=unit, where=valid[:, None])
    return unit, valid


def _row_keys(rows: list[dict]) -> None:
    seen: set[tuple[str, str, str]] = set()
    known: dict[tuple[str, str], tuple] = {}
    for row in rows:
        if (any(not isinstance(row.get(key), str) or not row[key] for key in ("record_id", "domain", "trajectory_id", "condition"))
                or not _integer(row.get("step")) or row["step"] < 0 or not isinstance(row.get("metadata", {}), dict)):
            raise ValueError("A metric row requires domain, trajectory, nonnegative integer step, record identity and condition")
        record = row["domain"], row["record_id"]
        condition = (*record, row["condition"])
        if condition in seen:
            raise ValueError(f"Duplicate anchor within condition: {condition}")
        seen.add(condition)
        identity = row["trajectory_id"], row["step"], *(_label(row.get("metadata", {}).get(key)) for key in _MATCH_FIELDS)
        if known.setdefault(record, identity) != identity:
            raise ValueError(f"Conditions disagree on anchor metadata: {record}")
        meta = row.get("metadata", {})
        history = meta.get("history_length", 1)
        start = meta.get("window_start_step", row["step"] if history == 1 else None)
        if not _integer(history) or history < 1 or not _integer(start) or not 0 <= start <= row["step"]:
            raise ValueError(f"Invalid causal window for anchor: {record}")


def _cohorts(rows: list[dict], scope: GeometryScope) -> dict:
    groups: dict = defaultdict(lambda: defaultdict(dict))
    for index, row in enumerate(rows):
        meta = row.get("metadata", {})
        if (row["condition"] not in scope.conditions or row["trajectory_id"] == "__rules__" or meta.get("anchor")
                or (scope.domain is not None and scope.domain != row["domain"])
                or (scope.split is not None and scope.split != _label(meta.get("split")))
                or (scope.source is not None and scope.source != _source(meta))):
            continue
        population = "public_reference" if meta.get("split") == "public_reference" else "trajectory_corpus"
        cohort = (row["domain"], _label(meta.get("global_task")), _label(meta.get("step_unit")), population)
        groups[cohort][row["condition"]][row["record_id"]] = index
    return groups


def _pair_distances(unit: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    distances = np.empty(len(a), dtype=np.float64)
    chunk = max(1, 1_048_576 // unit.shape[1])
    for start in range(0, len(a), chunk):
        end = start + chunk
        similarity = np.einsum("ij,ij->i", unit[a[start:end]], unit[b[start:end]])
        distances[start:end] = 1 - np.clip(similarity, -1, 1)
    # Avoid assigning different ranks to differences at float32 dot-product precision.
    return np.round(distances, 6)


def _partial_spearman(a: np.ndarray, b: np.ndarray, control: np.ndarray) -> float | None:
    if len(a) < 4:
        return None
    x, y, z = (ranks - ranks.mean() for ranks in (_ranks(a), _ranks(b), _ranks(control)))
    denom = float(z @ z)
    if denom > 0:
        x, y = x - z * (x @ z / denom), y - z * (y @ z / denom)
    scales = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.clip(x @ y / scales, -1, 1)) if scales > 1e-10 else None


def _summary(metric: str, episode: str, estimate: float | None, records: int, n: int, *,
             reason: str = "insufficient_variation", **extra) -> dict:
    return {"metric": metric, "episode": episode, "estimate": estimate, "anchor_records": records, "denominator": n,
            "status": "measured" if estimate is not None else reason, **extra}


def _episode_correlations(unit: np.ndarray, rows: list[dict], starts: np.ndarray, positions: np.ndarray, episode: str,
                          seed: int, key: tuple[str, ...], limit: int) -> list[dict]:
    n = len(positions)
    steps = np.array([rows[i]["step"] for i in positions])
    if len(set(steps)) != n:
        raise ValueError(f"Repeated anchor step within episode: {episode}")
    metadata = [rows[i].get("metadata", {}) for i in positions]
    progress = np.array([_numeric(item.get("progress")) for item in metadata])
    a, b = _pairs(n, limit, _rng(seed, (*key, episode, "temporal")))
    distance = _pair_distances(unit, positions[a], positions[b])
    lag = steps[b] - steps[a]
    nonoverlap = starts[positions[b]] > steps[a]
    progress_diff = np.round(np.abs(progress[b] - progress[a]), 12)
    supplied = np.isfinite(progress_diff)
    result = [
        _summary("temporal_cosine_distance_spearman", episode, _spearman(lag, distance), n, len(a),
                 pair_population=n * (n - 1) // 2, median_pair_lag=float(np.median(lag)) if len(lag) else None),
        _summary("temporal_nonoverlapping_cosine_distance_spearman", episode, _spearman(lag[nonoverlap], distance[nonoverlap]),
                 n, int(nonoverlap.sum()), reason="no_nonoverlapping_sampled_pairs" if not nonoverlap.any() else "insufficient_variation"),
        _summary("temporal_progress_adjusted_spearman", episode,
                 _partial_spearman(lag[supplied], distance[supplied], progress_diff[supplied]), n,
                 int(supplied.sum()), reason="no_progress_pairs" if not supplied.any() else "no_independent_rank_variation"),
        _summary("progress_delta_cosine_distance_spearman", episode, _spearman(progress_diff[supplied], distance[supplied]), n,
                 int(supplied.sum()), reason="no_progress_pairs" if not supplied.any() else "insufficient_variation"),
    ]
    goals: dict[str, list[tuple[int, float]]] = defaultdict(list)
    verified = [int(i) for i, item in zip(positions, metadata, strict=True) if item.get("goal_observed") is True]
    for i, item in zip(positions, metadata, strict=True):
        kind = _label(item.get("goal_distance_kind"))
        goal_distance = _numeric(item.get("goal_distance"))
        if kind is not None and math.isfinite(goal_distance):
            goals[kind].append((int(i), goal_distance))
    if not goals:
        result.append(_summary("goal_distance", episode, None, n, 0, reason="missing_goal_distance", goal_distance_kind=None))
    for kind, known in sorted(goals.items()):
        candidates = np.array([i for i, _ in known], dtype=int)
        target = np.array([value for _, value in known])
        observed = verified[0] if verified else None
        basis = "observed_distance_protocol" if kind in _OBSERVED_GOAL_KINDS else "proxy_or_unclassified"
        if observed is not None:
            eligible = candidates != observed
            cos_dist = _pair_distances(unit, candidates[eligible], np.full(int(eligible.sum()), observed))
            result.append(_summary("observed_goal_reference_spearman", episode, _spearman(target[eligible], cos_dist), n,
                                   len(cos_dist), goal_distance_kind=kind, goal_reference_record_id=rows[observed]["record_id"],
                                   goal_reference_distance=dict(known).get(observed), distance_basis=basis))
        else:
            result.append(_summary("observed_goal_reference_spearman", episode, None, n, 0, reason="verified_goal_reference_absent",
                                   goal_distance_kind=kind, distance_basis=basis))
        ga, gb = _pairs(len(known), limit, _rng(seed, (*key, episode, "goal", kind)))
        estimated = _spearman(np.abs(target[gb] - target[ga]), _pair_distances(unit, candidates[ga], candidates[gb]))
        result.append(_summary("goal_distance_delta_spearman", episode, estimated, n, len(ga), goal_distance_kind=kind,
                               distance_basis=basis))
    return result


def _uniform_hit(n: int, positives: int, k: int) -> float:
    if positives <= 0 or k <= 0:
        return 0.0
    if k > n - positives:
        return 1.0
    return 1 - math.prod((n - positives - j) / (n - j) for j in range(k))


def _topk(scores: np.ndarray, positive: np.ndarray, k: int) -> tuple[float, float]:
    k = min(len(scores), k)
    boundary = np.partition(scores, len(scores) - k)[len(scores) - k]
    above = scores > boundary + _NEAR
    tied = np.abs(scores - boundary) <= _NEAR
    slots = k - int(above.sum())
    found = int((positive & above).sum())
    tied_found = int((positive & tied).sum())
    hit = 1.0 if found else _uniform_hit(int(tied.sum()), tied_found, slots)
    precision = (found + slots * tied_found / int(tied.sum())) / k
    return hit, precision


def _query_keys(episodes: dict[str, np.ndarray], seed: int, key: tuple[str, ...], max_queries: int,
                eligible: np.ndarray) -> dict[str, np.ndarray]:
    chosen = {}
    for episode, positions in episodes.items():
        flags = positions[eligible[positions]]
        rng = _rng(seed, (*key, episode))
        chosen[episode] = np.sort(rng.choice(flags, min(max_queries, len(flags)), replace=False))
    return chosen


def _similarities(unit: np.ndarray, queries: dict[str, np.ndarray]):
    vectors = unit.astype(np.float64, copy=False)
    ordered = [(episode, int(i)) for episode, indices in queries.items() for i in indices]
    chunk = min(128, max(1, 4_194_304 // len(unit)))
    for start in range(0, len(ordered), chunk):
        block = ordered[start:start + chunk]
        # The same public view can appear more than once. Resolve ties at the
        # pair-distance resolution before a threaded BLAS kernel can affect ranking.
        values = np.round(np.clip(vectors[[i for _, i in block]] @ vectors.T, -1.0, 1.0), 6)
        yield from ((episode, i, score) for (episode, i), score in zip(block, values, strict=True))


def _future_retrieval(unit: np.ndarray, steps: np.ndarray, starts: np.ndarray, episodes: dict[str, np.ndarray], seed: int,
                      key: tuple[str, ...], max_queries: int, band: int, time_match_radius: float) -> list[dict]:
    identities = np.arange(len(unit))
    next_positions = {}
    relative_time = np.zeros(len(unit))
    episode_ids = np.empty(len(unit), dtype=int)
    for episode_index, (episode, positions) in enumerate(episodes.items()):
        current_steps, window_starts = steps[positions], starts[positions]
        if (np.diff(window_starts) < 0).any():
            raise ValueError(f"Trailing-window starts must be monotone within episode: {episode}")
        first_after_end = np.searchsorted(window_starts, current_steps, side="right")
        relative_time[positions] = (current_steps - current_steps[0]) / max(1, current_steps[-1] - current_steps[0])
        episode_ids[positions] = episode_index
        for i, index in zip(positions, first_after_end, strict=True):
            if index < len(positions):
                next_positions[int(i)] = positions[index:index + band]
    eligible = np.array([i in next_positions for i in identities])
    queries = _query_keys(episodes, seed, (*key, "retrieval"), max_queries, eligible)
    measures: dict = defaultdict(list)
    for episode, query, score in _similarities(unit, queries):
        overlap = (episode_ids == episode_ids[query]) & (starts <= steps[query]) & (steps >= starts[query])
        for label, targets in (("exact_next", next_positions[query][:1]), ("future_band", next_positions[query])):
            positive_all = np.isin(identities, targets)
            target_times = relative_time[targets]
            time_match = (relative_time >= target_times.min() - time_match_radius) & (relative_time <= target_times.max() + time_match_radius)
            for gallery_kind, gallery in (("all_nonoverlapping", ~overlap), ("target_time_matched", ~overlap & time_match)):
                if int(gallery.sum()) <= len(targets):
                    continue
                positives = positive_all[gallery]
                delay = float(np.mean(steps[targets] - steps[query]))
                for k in _NEIGHBOURS:
                    hit, _ = _topk(score[gallery], positives, k)
                    chance = _uniform_hit(len(positives), len(targets), min(len(positives), k))
                    measures[(episode, label, k, gallery_kind)].append((hit, chance, len(positives), len(targets), delay))
    result = []
    for episode, positions in episodes.items():
        for label in ("exact_next", "future_band"):
            for k in _NEIGHBOURS:
                for gallery_kind in ("all_nonoverlapping", "target_time_matched"):
                    observed = measures[episode, label, k, gallery_kind]
                    agg = list(map(_mean, zip(*observed))) if observed else [None] * 5
                    eligible_count = int(eligible[positions].sum())
                    result.append(_summary(f"retrieval_{label}_hit_at_{k}", episode, agg[0], len(positions), len(observed),
                                           reason="no_nonoverlapping_future_targets" if not eligible_count else "no_negative_candidates",
                                           chance=agg[1], mean_gallery_size=agg[2], mean_positives=agg[3], mean_target_step_lag=agg[4],
                                           eligible_queries=eligible_count, sampled_queries=len(queries[episode]), analysis_variant=gallery_kind))
    return result


def _semantic_geometry(unit: np.ndarray, rows: list[dict], episodes: dict[str, np.ndarray], seed: int,
                       key: tuple[str, ...], max_queries: int, label_field: str, query_split: str | None,
                       gallery_split: str | None) -> tuple[list[dict], list[dict]]:
    labels = [_label(row.get("metadata", {}).get(label_field)) for row in rows]
    assigned = {label: rank for rank, label in enumerate(sorted(set(labels) - {None}))}
    label_ids = np.array([assigned.get(label, -1) for label in labels])
    trajectory_ids = np.array([row["trajectory_id"] for row in rows])
    splits = np.array([_label(row.get("metadata", {}).get("split")) or "unknown" for row in rows])
    queries_allowed = splits == query_split if query_split is not None else np.ones(len(rows), dtype=bool)
    gallery_allowed = splits == gallery_split if gallery_split is not None else np.ones(len(rows), dtype=bool)
    if gallery_split == "train":
        gallery_allowed &= np.array([row.get("metadata", {}).get("retrieval_index_eligible") is not False for row in rows])
    variant = f"{label_field}:{query_split or 'all'}->{gallery_split or 'all'}"
    support = []
    supported = set()
    for label, i in assigned.items():
        in_class = label_ids == i
        query_episodes = set(trajectory_ids[in_class & queries_allowed])
        gallery_episodes = set(trajectory_ids[in_class & gallery_allowed])
        distinct_query_gallery = query_episodes and gallery_episodes and len(query_episodes | gallery_episodes) >= 2
        if distinct_query_gallery:
            supported.add(i)
        support.append({"semantic_label_field": label_field, "semantic_label": label, "records": int(in_class.sum()),
                        "episodes": len(set(trajectory_ids[in_class])), "query_episodes": len(query_episodes),
                        "gallery_episodes": len(gallery_episodes), "has_independent_support": bool(distinct_query_gallery),
                        "analysis_variant": variant})
    supported_labels = np.isin(label_ids, list(supported)) if len(supported) >= 2 else np.zeros(len(rows), dtype=bool)
    eligible = queries_allowed & supported_labels
    queries = _query_keys(episodes, seed, (*key, "semantics", variant), max_queries, eligible)
    measures: dict = defaultdict(list)
    for episode, query, score in _similarities(unit, queries):
        gallery = gallery_allowed & supported_labels & (trajectory_ids != episode)
        positive = label_ids[gallery] == label_ids[query]
        if not positive.any() or positive.all():
            continue
        score = score[gallery]
        other = label_ids[gallery][~positive]
        group_count = np.bincount(other, minlength=len(assigned))
        group_dist = np.bincount(other, weights=1 - score[~positive], minlength=len(assigned))
        a = float(np.mean(1 - score[positive]))
        b = float(np.min(group_dist[group_count > 0] / group_count[group_count > 0]))
        silhouette = (b - a) / max(a, b) if max(a, b) > _NEAR else 0.0
        chance = float(np.mean(positive))
        measures[(episode, "semantic_cross_episode_silhouette")].append((silhouette, None, len(positive)))
        for k in _NEIGHBOURS:
            _, precision = _topk(score, positive, k)
            measures[(episode, f"semantic_cross_episode_precision_at_{k}")].append((precision, chance, len(positive)))
    measured = []
    for episode, positions in episodes.items():
        for metric in ("semantic_cross_episode_silhouette", *(f"semantic_cross_episode_precision_at_{k}" for k in _NEIGHBOURS)):
            observed = measures[episode, metric]
            values, chance, gallery_sizes = zip(*observed) if observed else ((), (), ())
            measured.append(_summary(metric, episode, _mean(values), len(positions), len(observed),
                                     reason="fewer_than_two_supported_cross_episode_classes" if len(supported) < 2 else "no_cross_episode_gallery",
                                     chance=_mean(tuple(v for v in chance if v is not None)), mean_gallery_size=_mean(gallery_sizes),
                                     eligible_queries=int(eligible[positions].sum()), sampled_queries=len(queries[episode]),
                                     analysis_variant=variant, semantic_label_field=label_field))
    return measured, support


def _interval(values: list[float], draws: int, seed: int, key: tuple[str, ...]) -> tuple[float | None, float | None]:
    if len(values) < 2 or draws == 0:
        return None, None
    sample = np.asarray(values)
    rng = _rng(seed, key)
    estimates = []
    chunk = max(1, min(draws, 262_144 // len(values)))
    for offset in range(0, draws, chunk):
        indices = rng.integers(len(values), size=(min(chunk, draws - offset), len(values)))
        estimates.extend(sample[indices].mean(axis=1))
    a, b = np.quantile(estimates, [0.025, 0.975])
    return float(a), float(b)


def _aggregates(rows: list[dict], baseline: str | None, draws: int, seed: int, key: tuple[str, ...]) -> tuple[list[dict], list[dict]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["condition"], row["metric"], row.get("goal_distance_kind"), row.get("distance_basis"), row.get("analysis_variant")].append(row)
    estimates, deltas = [], []
    for group, entries in grouped.items():
        condition, metric, kind, basis, variant = group
        observed = {row["episode"]: row for row in entries if row["estimate"] is not None}
        values = [row["estimate"] for row in observed.values()]
        patterns = tuple(v or "" for v in group)
        low, high = _interval(values, draws, seed, (*key, *patterns))
        info = {"condition": condition, "metric": metric, "goal_distance_kind": kind, "distance_basis": basis, "analysis_variant": variant}
        retrieval_support = {field: _mean([r[field] for r in observed.values() if r.get(field) is not None])
                             for field in ("mean_gallery_size", "mean_positives", "mean_target_step_lag", "median_pair_lag")}
        estimates.append(info | {"estimate": _mean(values), "ci95_low": low, "ci95_high": high, "episodes": len(entries),
                                  "measured_episodes": len(values), "denominator": sum(row["denominator"] for row in entries),
                                  "chance": _mean([r["chance"] for r in observed.values() if r.get("chance") is not None]),
                                  "eligible_queries": sum(row.get("eligible_queries", 0) for row in entries) if "eligible_queries" in entries[0] else None,
                                  "status": "measured" if values else "unmeasured",
                                  "status_counts": dict(Counter(row["status"] for row in entries))} | retrieval_support)
        if baseline is not None and condition != baseline:
            reference = {r["episode"]: r["estimate"] for r in grouped.get((baseline, metric, kind, basis, variant), [])
                         if r["estimate"] is not None}
            paired = sorted(set(reference) & set(observed))
            changes = [observed[episode]["estimate"] - reference[episode] for episode in paired]
            low, high = _interval(changes, draws, seed, (*key, *patterns, "paired", baseline))
            deltas.append(info | {"baseline": baseline, "estimate": _mean(changes), "ci95_low": low, "ci95_high": high,
                                  "paired_episodes": len(paired), "status": "measured" if changes else "no_measured_episode_pairs"})
    return estimates, deltas


def _write_tables(output_dir: Path, result: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "geometry_metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    for field in ("coverage", "metrics", "episode_metrics", "paired_deltas", "semantic_class_support"):
        rows = result[field]
        columns = list(dict.fromkeys(["scope", "domain", "global_task", "step_unit", "population", *(key for row in rows for key in row)]))
        with (output_dir / f"geometry_{field}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows({key: json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else value
                              for key, value in row.items()} for row in rows)


def evaluate_geometry(embeddings: np.ndarray, rows: list[dict], output_dir: Path | None = None, *,
                      scopes: Sequence[GeometryScope] | None = None, seed: int = 0, max_pairs: int = 10_000,
                      max_queries_per_episode: int = 128, future_band: int = 3, time_match_radius: float = 0.1,
                      bootstrap_draws: int = 2_000, semantic_query_split: str | None = None,
                      semantic_gallery_split: str | None = None) -> dict:
    """Evaluate matched conditions with a fixed gallery and resample independent episodes only."""
    if seed < 0 or max_pairs < 1 or max_queries_per_episode < 1 or future_band < 1 or bootstrap_draws < 0 or not 0 <= time_match_radius <= 1:
        raise ValueError("Sampling limits must be positive, with nonnegative seed and bootstrap draws")
    unit, valid = _unit_vectors(embeddings, len(rows))
    _row_keys(rows)
    if scopes is None:
        scopes = [GeometryScope(c, (c,)) for c in sorted({row["condition"] for row in rows})]
    if not scopes or len({scope.name for scope in scopes}) != len(scopes):
        raise ValueError("Scope names must be distinct and nonempty")
    result: dict[str, Any] = {
        "dimension": unit.shape[1], "seed": seed, "max_pairs_per_episode": max_pairs, "future_band_observed_positions": future_band,
        "max_queries_per_episode": max_queries_per_episode, "bootstrap_draws": bootstrap_draws, "time_match_radius": time_match_radius,
        "semantic_query_split": semantic_query_split, "semantic_gallery_split": semantic_gallery_split,
        "independent_unit": "trajectory_id within domain, global task, step unit and population",
        "definitions": {
            "temporal": "Spearman cosine distance versus actual step gap on uniformly sampled ordered-time pairs from each episode, "
                        "with a nonoverlapping sensitivity for trailing windows. Correlation distances are rounded to 1e-6 to limit numerical tie noise.",
            "progress_adjusted": "Partial Spearman of step gap and cosine distance residualised on the absolute progress gap.",
            "future_retrieval": "First nonoverlapping future anchor or next nonoverlapping band in that episode. The gallery excludes the query "
                                "and overlapping windows in its episode. A sensitivity gallery restricts normalised episode time to the target "
                                "range plus the declared radius. Common seeded queries, uniform-ranking chance and fractional ties. "
                                "Neighbour similarities use float64 cosine scores rounded to six decimal places.",
            "goal": "Reference similarity to the first explicitly verified goal frame with measured numeric goal distance or proxy. "
                    "A proxy value of zero is insufficient as a reference. Pairwise numeric changes are reported separately by kind.",
            "semantic": "Cross-episode chance-adjustable neighbour precision and cosine silhouette with two-episode class support. "
                        "Observed effects and stated intent labels are separate. Intended-label retrieval is descriptive in instruction-bearing conditions.",
            "aggregation": "The means and paired contrasts weight episodes equally. The percentile bootstrap resamples only measured episodes. One episode has no interval.",
        }, "coverage": [], "metrics": [], "episode_metrics": [], "paired_deltas": [], "semantic_class_support": [],
    }
    for scope in scopes:
        cohorts = _cohorts(rows, scope)
        if not cohorts:
            result["coverage"].append({"scope": scope.name, "domain": scope.domain, "status": "no_applicable_records",
                                       "conditions": list(scope.conditions), "matched_anchors": 0, "episodes": 0})
        for (domain, task, step_unit, population), maps in sorted(cohorts.items(), key=lambda item: tuple(v or "" for v in item[0])):
            condition_counts = {c: len(maps.get(c, {})) for c in scope.conditions}
            condition_episodes = {c: len({rows[i]["trajectory_id"] for i in maps.get(c, {}).values()}) for c in scope.conditions}
            matched = set.intersection(*(set(maps.get(c, {})) for c in scope.conditions))
            common = {record for record in matched if all(valid[maps[c][record]] for c in scope.conditions)}
            first = maps.get(scope.conditions[0], {})
            anchors = sorted(common, key=lambda a: (rows[first[a]]["trajectory_id"], rows[first[a]]["step"], a))
            aligned = [rows[first[a]] for a in anchors]
            episode_groups: dict[str, list[int]] = defaultdict(list)
            for i, row in enumerate(aligned):
                episode_groups[row["trajectory_id"]].append(i)
            episodes = {episode: np.array(indices) for episode, indices in episode_groups.items()}
            group = {"scope": scope.name, "domain": domain, "global_task": task, "step_unit": step_unit, "population": population}
            result["coverage"].append(group | {"conditions": list(scope.conditions), "condition_records": condition_counts,
                                               "condition_episodes": condition_episodes,
                                               "common_records_before_vector_filter": len(matched), "matched_anchors": len(common),
                                               "invalid_common_vectors": len(matched) - len(common), "episodes": len(episodes),
                                               "anchor_ids_sha256": hashlib.sha256(json.dumps(anchors).encode()).hexdigest(),
                                               "sources": dict(Counter(_source(row.get("metadata", {})) or "unknown" for row in aligned)),
                                               "splits": dict(Counter(_label(row.get("metadata", {}).get("split")) or "unknown" for row in aligned)),
                                               "episode_outcomes": dict(Counter(_label(row.get("metadata", {}).get("episode_outcome")) or "unknown"
                                                                                for row in aligned)),
                                               "status": "compared" if common else "no_common_valid_anchors"})
            if not common:
                continue
            scope_key = scope.name, domain, task or "", step_unit or "", population
            steps = np.array([row["step"] for row in aligned])
            starts = np.array([row.get("metadata", {}).get("window_start_step", row["step"]) for row in aligned])
            queries = min(max_queries_per_episode, max(1, 4096 // len(episodes)))
            details = []
            for condition in scope.conditions:
                values = unit[[maps[condition][a] for a in anchors]]
                correlations = [row for episode, ids in episodes.items()
                                for row in _episode_correlations(values, aligned, starts, ids, episode, seed, scope_key, max_pairs)]
                retrieval = _future_retrieval(values, steps, starts, episodes, seed, scope_key, queries, future_band, time_match_radius)
                details.extend(group | {"condition": condition} | row for row in (*correlations, *retrieval))
                for label in ("semantic_label", "semantic_intent_label"):
                    semantic, support = _semantic_geometry(values, aligned, episodes, seed, scope_key, queries, label,
                                                           semantic_query_split, semantic_gallery_split)
                    details.extend(group | {"condition": condition} | row for row in semantic)
                    if condition == scope.conditions[0]:
                        result["semantic_class_support"].extend(group | row for row in support)
            metrics, deltas = _aggregates(details, scope.baseline, bootstrap_draws, seed, scope_key)
            result["episode_metrics"].extend(details)
            result["metrics"].extend(group | row for row in metrics)
            result["paired_deltas"].extend(group | row for row in deltas)
    if output_dir is not None:
        _write_tables(output_dir, result)
    return result
