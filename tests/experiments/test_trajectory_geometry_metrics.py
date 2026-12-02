"""Synthetic evaluation fixtures. No embedding provider or simulator is needed."""

import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from carl.icl.trajectory_embeddings.geometry_metrics import GeometryScope, _similarities, evaluate_geometry


def anchors(episode, count, condition="obs", *, split="development", history=1):
    return [{"record_id": f"{episode}/{step}", "domain": "craftax", "trajectory_id": episode, "step": step,
             "condition": condition, "metadata": {"global_task": "Reach a verified goal", "split": split,
                 "step_unit": "primitive", "history_length": history, "window_start_step": max(0, step - history + 1)}}
            for step in range(count)]


def metric(result, name, *, condition="obs", variant=None):
    rows = result["metrics"]
    return next(row for row in rows if row["metric"] == name and row["condition"] == condition and row["analysis_variant"] == variant)


def arc(count):
    angles = np.linspace(0, 1, count)
    return np.column_stack((np.cos(angles), np.sin(angles)))


def test_matched_conditions_keep_anchor_denominators_and_episode_bootstrap(tmp_path):
    current = anchors("a", 8) + anchors("b", 8)
    control = anchors("a", 8, "control") + anchors("b", 8, "control")[:-1]
    rows = current + control
    unit = np.r_[arc(8), arc(8), arc(8), arc(8)[:-1]]
    unit[8] = 0
    scopes = [GeometryScope("model-v-control", ("obs", "control"), baseline="control")]
    output = evaluate_geometry(unit, rows, tmp_path, scopes=scopes, bootstrap_draws=200)
    coverage, = output["coverage"]
    assert coverage["condition_records"] == {"obs": 16, "control": 15}
    assert coverage["common_records_before_vector_filter"] == 15
    assert coverage["matched_anchors"] == 14
    assert coverage["invalid_common_vectors"] == 1
    point = metric(output, "temporal_cosine_distance_spearman")
    assert point["estimate"] > 0.99
    assert point["measured_episodes"] == 2
    assert point["ci95_low"] > 0.99
    delta = next(x for x in output["paired_deltas"] if x["metric"] == point["metric"])
    assert delta["paired_episodes"] == 2
    assert delta["estimate"] == pytest.approx(0)
    assert json.loads((tmp_path / "geometry_metrics.json").read_text()) == output
    assert (tmp_path / "geometry_coverage.csv").is_file()


def test_future_gallery_excludes_overlapping_causal_windows_with_tie_chance():
    rows = anchors("a", 7, history=3) + anchors("b", 7, history=3)
    embeds = np.ones((len(rows), 2))
    result = evaluate_geometry(embeds, rows, future_band=2, seed=13)
    name = "retrieval_exact_next_hit_at_1"
    primary = metric(result, name, variant="all_nonoverlapping")
    sensitivity = metric(result, name, variant="target_time_matched")
    assert primary["denominator"] == sensitivity["denominator"] == 8
    assert primary["estimate"] == pytest.approx(primary["chance"])
    assert sensitivity["estimate"] == pytest.approx(sensitivity["chance"])
    assert sensitivity["chance"] == pytest.approx(0.5)
    selected = [x for x in result["episode_metrics"] if x["metric"] == name]
    assert all(x["mean_target_step_lag"] == 3 and x["eligible_queries"] == 4 for x in selected)


def test_one_frame_cosine_neighbours_are_thread_independent_at_ties():
    random = np.random.default_rng(42)
    vectors = random.normal(size=(64, 1024)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors[1] = vectors[0]
    queries = {"one": np.arange(len(vectors))}
    precise = vectors.astype(np.float64)
    expected = np.round(np.clip(precise @ precise.T, -1.0, 1.0), 6)
    for threads in (1, 2):
        with threadpool_limits(limits=threads, user_api="blas"):
            scores = np.stack([score for _, _, score in _similarities(vectors, queries)])
        np.testing.assert_array_equal(scores, expected)
        np.testing.assert_array_equal(scores[:, 0], scores[:, 1])


def test_actual_goal_reference_does_not_follow_proxy_zero_and_needs_no_proxy_zero():
    rows = anchors("one", 6)
    for i, row in enumerate(rows):
        row["metadata"].update(goal_distance=6 - i, goal_distance_kind="remaining_proxy", progress=i)
    rows[-1]["metadata"]["goal_observed"] = True
    first = evaluate_geometry(arc(6), rows)
    summary = metric(first, "observed_goal_reference_spearman")
    assert summary["estimate"] == pytest.approx(1)
    assert summary["distance_basis"] == "proxy_or_unclassified"
    assert summary["ci95_low"] is None
    assert any(row.get("goal_reference_distance") == 1 for row in first["episode_metrics"])
    assert metric(first, "temporal_progress_adjusted_spearman")["estimate"] is None
    rows[-1]["metadata"].update(goal_observed=False, goal_distance=0)
    second = evaluate_geometry(arc(6), rows)
    assert metric(second, "observed_goal_reference_spearman")["estimate"] is None
    assert metric(second, "goal_distance_delta_spearman")["estimate"] > 0.9


def test_cross_episode_semantics_keep_actual_and_stated_separate_and_query_only_held():
    rows = anchors("training", 4, split="train") + anchors("held", 4, split="development")
    basis = np.eye(2)[[0, 0, 1, 1] * 2]
    for index, row in enumerate(rows):
        row["metadata"]["semantic_label"] = "gather" if basis[index, 0] else "craft"
        row["metadata"]["semantic_intent_label"] = "always-same"
    result = evaluate_geometry(basis, rows, semantic_query_split="development", semantic_gallery_split="train")
    actual = metric(result, "semantic_cross_episode_precision_at_1", variant="semantic_label:development->train")
    intended = metric(result, "semantic_cross_episode_precision_at_1", variant="semantic_intent_label:development->train")
    assert (actual["estimate"], actual["chance"], actual["denominator"], actual["measured_episodes"]) == (1, 0.5, 4, 1)
    assert intended["estimate"] is None
    assert actual["ci95_low"] is None


def test_bad_windows_or_duplicated_id_are_rejected_before_export(tmp_path):
    rows = anchors("one", 4, history=2)
    rows[1]["metadata"]["window_start_step"] = 2
    with pytest.raises(ValueError, match="Invalid causal window"):
        evaluate_geometry(arc(4), rows, tmp_path / "invalid")
    rows[1] = rows[0].copy()
    with pytest.raises(ValueError, match="Duplicate anchor"):
        evaluate_geometry(arc(4), rows, tmp_path / "duplicate")
    assert list(tmp_path.iterdir()) == []


def test_absent_condition_has_explicit_coverage_without_imputation():
    result = evaluate_geometry(arc(6), anchors("one", 6), scopes=[GeometryScope("missing", ("obs", "image"))])
    row, = result["coverage"]
    assert row["matched_anchors"] == 0
    assert row["status"] == "no_common_valid_anchors"
    assert result["metrics"] == []


def test_public_reference_remains_its_own_single_episode_population():
    rows = anchors("public", 6, split="public_reference") + anchors("one", 6) + anchors("two", 6)
    result = evaluate_geometry(np.tile(arc(6), (3, 1)), rows)
    support = {row["population"]: row["episodes"] for row in result["coverage"]}
    assert support == {"public_reference": 1, "trajectory_corpus": 2}
    metrics = [row for row in result["metrics"] if row["population"] == "public_reference"]
    assert metrics and all(row["ci95_low"] is None for row in metrics)
