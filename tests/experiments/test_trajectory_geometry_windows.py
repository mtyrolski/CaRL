import numpy as np

from carl.icl.trajectory_embeddings.experiment import build_plan
from carl.icl.trajectory_embeddings.geometry import choose_support, pool_windows


def record(episode, step, *, split="train", instruction="Gather wood"):
    return {"record_id": f"{episode}-{step}", "trajectory_id": episode, "step": step, "domain": "craftax",
            "observation": f"T: {step + 900} World tick {step + 900}. Dry grass.", "instruction": instruction,
            "metadata": {"split": split, "global_task": "Reach the next floor.", "future_marker": "hidden future"}}


def test_window_history_ends_at_anchor_and_stops_at_missing_step():
    rows = [record(name, step) for name in ("a", "b") for step in (0, 1, 2, 4, 5)]
    support, selection = choose_support(rows, anchors_per_episode=5, support_budget=10, horizons=(1, 4))
    assert len(support) == 10
    assert selection["windows"]["a-2"] == ["a-0", "a-1", "a-2"]
    assert selection["windows"]["a-5"] == ["a-4", "a-5"]
    assert selection["anchors_with_history"] == {"1": 10, "4": 0}


def test_window_vector_uses_only_the_chronological_suffix():
    rows = [record("a", step) | {"condition": "observation_text"} for step in range(6)]
    selection = {"horizons": [1, 4], "windows": {"a-4": ["a-1", "a-2", "a-3", "a-4"]}}
    vectors = np.array([[0, -1], [1, 0], [1, 0], [1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    pooled, anchors = pool_windows(vectors, rows, selection, 4)
    np.testing.assert_allclose(pooled[0], np.array([3, 1]) / np.sqrt(10), atol=1e-6)
    assert anchors[0]["metadata"]["window_start_step"] == 1
    assert anchors[0]["record_id"] == "a-4"


def test_model_input_binds_train_donor_and_removes_clock_and_future_metadata():
    query = record("evaluation", 7, split="historical_evaluation", instruction="After decision 810, gather wood.")
    donors = [record("development", 2, split="development", instruction="Exploit the hidden future."),
              record("train", 3, instruction="Turn #18 towards the visible stone.")]
    plan = build_plan([query], {"craftax": "Movement may change facing."}, strict_clock=True, cross_episode_shuffle=True,
                      shuffle_pool=donors,
                      conditions=["observation_text", "observation_with_task", "observation_with_instruction",
                                  "observation_with_rules_and_shuffled_instruction"])
    assert len(plan["unique_texts"]) == 4
    for text in plan["unique_texts"]:
        assert all(value not in text for value in ("907", "810", "18", "hidden future", "evaluation-7"))
    shuffled = plan["rows"][-1]
    assert "visible stone" in shuffled["input_text"]
    assert shuffled["shuffled_source_record_id"] == "train-3"
