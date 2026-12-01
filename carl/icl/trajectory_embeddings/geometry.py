"""Select public trajectory anchors and build causal, phase-matched windows."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import zip_longest

import numpy as np

from .encoder import unit_vectors
from .experiment import redact_clock

TEXT_CONDITIONS = (
    "observation_text", "observation_with_rules", "observation_with_task", "observation_with_instruction",
    "observation_with_rules_and_instruction", "observation_with_shuffled_instruction",
    "observation_with_rules_and_shuffled_instruction", "instruction_text",
)
IMAGE_CONDITIONS = ("image", "image_rules_fusion", "image_instruction_fusion", "image_shuffled_instruction_fusion")
HORIZONS = (1, 4, 8, 16, 32)


def _anchor_positions(length: int, n: int) -> list[int]:
    if length <= n:
        return list(range(length))
    positions = np.rint(np.linspace(0, length - 1, n)).astype(int).tolist()
    # Give start, terminal and midgame frames precedence under a fixed support budget.
    return list(dict.fromkeys([positions[0], positions[-1], *positions[1:-1]]))


def _episode_anchors(episode: list[dict], count: int) -> list[dict]:
    if episode[0]["metadata"].get("split") != "public_reference":
        return [episode[index] for index in _anchor_positions(len(episode), count)]
    floors: dict[int | None, list[dict]] = defaultdict(list)
    for row in episode:
        floors[row["metadata"].get("floor")].append(row)
    strata = []
    for records in floors.values():
        n = len(records)
        positions = dict.fromkeys((n // 2, min(n - 1, max(0, n // 2 - 8)), n - 1, max(0, n // 2 - 16), 0))
        strata.append([records[index] for index in positions])
    return [row for bucket in zip_longest(*strata) for row in bucket if row is not None]


def choose_support(records: list[dict], *, anchors_per_episode: int, support_budget: int,
                   horizons: tuple[int, ...] = HORIZONS) -> tuple[list[dict], dict]:
    """Draw anchors deterministically while keeping an exact contiguous suffix for each."""
    if anchors_per_episode < 3 or support_budget < 1 or not horizons or min(horizons) != 1:
        raise ValueError("The study needs at least three requested anchors per episode, a budget and horizon 1")
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in records:
        groups[(row["domain"], row["trajectory_id"])].append(row)
    episodes = [sorted(rows, key=lambda row: row["step"]) for _, rows in sorted(groups.items())]
    keyed = {key: {row["step"]: row for row in rows} for key, rows in groups.items()}
    # The single public Astra episode gets early coverage across all its floors.
    episodes.sort(key=lambda rows: rows[0]["metadata"].get("split") != "public_reference")
    queues = [_episode_anchors(episode, anchors_per_episode) for episode in episodes]
    public = []
    for queue in queues:
        if queue[0]["metadata"].get("split") != "public_reference":
            continue
        first_by_floor = {}
        for row in queue:
            first_by_floor.setdefault(row["metadata"].get("floor"), row)
        public.extend(first_by_floor.values())
        public.extend(row for row in queue if row["metadata"].get("goal_observed"))
    selected, support = {}, {}
    for layer in [public, *zip_longest(*queues)]:
        for anchor in (row for row in layer if row is not None):
            if anchor["record_id"] in selected:
                continue
            sequence = keyed[anchor["domain"], anchor["trajectory_id"]]
            prefix = []
            for step in range(anchor["step"], max(-1, anchor["step"] - max(horizons)), -1):
                previous = sequence.get(step)
                if previous is None:
                    break
                prefix.append(previous)
            new = sum(row["record_id"] not in support for row in prefix)
            if len(support) + new > support_budget:
                # Leave space for later short suffixes and existing supporting records.
                continue
            support.update((row["record_id"], row) for row in prefix)
            selected[anchor["record_id"]] = [row["record_id"] for row in reversed(prefix)]
    if not selected:
        raise ValueError("The support budget cannot fit any trajectory anchor")
    ordered = sorted(support.values(), key=lambda row: (row["domain"], row["trajectory_id"], row["step"]))
    return ordered, {"schema_version": 1, "horizons": list(horizons), "windows": selected,
                     "anchor_count": len(selected), "support_count": len(support),
                     "anchors_per_episode_requested": anchors_per_episode, "support_budget": support_budget,
                     "available_records": len(records), "available_episodes": len(episodes),
                     "anchors_by_domain": dict(Counter(support[key]["domain"] for key in selected)),
                     "anchors_with_history": {str(k): sum(len(history) >= k for history in selected.values()) for k in horizons}}


def pool_windows(embeddings: np.ndarray, rows: list[dict], selection: dict, horizon: int,
                 *, pooling: str = "mean") -> tuple[np.ndarray, list[dict]]:
    """Embed a past-only window using its independently encoded observation vectors."""
    if pooling not in ("mean", "recency") or horizon not in selection["horizons"]:
        raise ValueError("Unsupported window length or pooling mode")
    if len(embeddings) != len(rows):
        raise ValueError("Embedding metadata is not aligned")
    by_condition: dict[str, dict[str, int]] = defaultdict(dict)
    for index, row in enumerate(rows):
        by_condition[row["condition"]][row["record_id"]] = index
    result, metadata = [], []
    for condition, indices in by_condition.items():
        for record_id, history in selection["windows"].items():
            if len(history) < horizon:
                continue
            suffix = history[-horizon:]
            if suffix[-1] != record_id:
                raise ValueError("A window must end on its own anchor")
            if not all(key in indices for key in suffix):
                continue
            positions = [indices[key] for key in suffix]
            first, final = rows[positions[0]], rows[positions[-1]]
            if any(rows[index]["trajectory_id"] != final["trajectory_id"]
                   or rows[index]["step"] != final["step"] - (horizon - offset - 1)
                   for offset, index in enumerate(positions)):
                raise ValueError("A causal window crossed an episode, a gap or the current observation")
            vectors = embeddings[positions]
            weights = np.arange(1, horizon + 1, dtype=np.float32) if pooling == "recency" else None
            result.append(np.average(vectors, axis=0, weights=weights))
            metadata.append({**final, "condition": condition, "metadata": final.get("metadata", {}) | {
                "history_length": horizon, "window_start_step": first["step"], "window_pooling": pooling,
                "history_record_ids": suffix}})
    if not result:
        return np.empty((0, embeddings.shape[1]), dtype=np.float32), []
    return unit_vectors(np.asarray(result)), metadata


def _symbolic(row: dict) -> dict[str, float]:
    public = row.get("metadata", {}).get("symbolic", {})
    grid = public.get("grid") or []
    features = {f"cell/{y}/{x}/{cell}": 1.0 for y, line in enumerate(grid) for x, cell in enumerate(line)}
    for group in ("inventory", "vitals"):
        values = public.get(group, {})
        if isinstance(values, dict):
            for name, value in values.items():
                if isinstance(value, (int, float)):
                    features[f"{group}/{name}/{value:g}"] = 1.0
    if isinstance(public.get("floor"), int):
        features[f"floor/{public['floor']}"] = 1.0
    return features


def baseline_vectors(records: list[dict], domain: str) -> dict[str, tuple[np.ndarray, list[dict]]]:
    """Fixed-coordinate public-state matching and train-fitted character TF-IDF."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_extraction.text import TfidfVectorizer

    rows = [row for row in records if row["domain"] == domain]
    symbolic = [(row, features) for row in rows if (features := _symbolic(row))]
    outputs = {}
    if symbolic:
        vectoriser = DictVectorizer(dtype=np.float32, sparse=False)
        vectors = vectoriser.fit_transform([features for _, features in symbolic])
        outputs["symbolic_state"] = (unit_vectors(vectors), [row for row, _ in symbolic])
    training = [redact_clock(row["observation"]) for row in rows if row["metadata"].get("split") == "train"]
    if training:
        vectoriser = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=4096, dtype=np.float32)
        vectoriser.fit(training)
        vectors = vectoriser.transform([redact_clock(row["observation"]) for row in rows]).toarray()
        valid = np.linalg.norm(vectors, axis=1) > 0
        outputs["tfidf"] = (vectors[valid], [row for keep, row in zip(valid, rows, strict=True) if keep])
    return {name: (values, [row | {"condition": name, "modality": "symbolic" if name == "symbolic_state" else "text"}
                            for row in metadata]) for name, (values, metadata) in outputs.items()}
