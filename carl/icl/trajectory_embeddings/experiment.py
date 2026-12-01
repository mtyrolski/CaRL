"""Plan comparable representation conditions before loading any model weights."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

CONDITIONS = (
    "observation_text", "rules_text", "observation_with_rules", "instruction_text",
    "observation_with_instruction", "observation_with_shuffled_instruction", "image",
    "image_rules_fusion", "image_instruction_fusion", "image_shuffled_instruction_fusion",
)
EXTENDED_CONDITIONS = (*CONDITIONS, "observation_with_task", "observation_with_rules_and_instruction",
                       "observation_with_rules_and_shuffled_instruction")
_PUBLIC_CLOCK = re.compile(
    r"(?i)(?<!\w)(?:world[ _-]+tick|tick|t:|step|decision|turn|frame)"
    r"\s*(?::|=|#)?\s*\d+(?:\.\d+)?\b"
)


def redact_clock(text: str) -> str:
    """Remove explicit chronological indices while retaining game mechanics and HUD values."""
    return _PUBLIC_CLOCK.sub("[clock omitted]", text)


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _signature(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_records(paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    ids: set[str] = set()
    positions: set[tuple[str, str, int]] = set()
    for path in paths:
        path = path.resolve()
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("record_id", "domain", "trajectory_id", "step"):
                if key not in row:
                    raise ValueError(f"{path}:{line_number}: missing {key}; run prepare first")
            if not isinstance(row["step"], int) or isinstance(row["step"], bool) or row["step"] < 0:
                raise ValueError("step must be a non-negative integer")
            position = (str(row["domain"]), str(row["trajectory_id"]), row["step"])
            if row["record_id"] in ids or position in positions:
                raise ValueError(f"Duplicate record or trajectory position: {row['record_id']}")
            ids.add(row["record_id"])
            positions.add(position)
            image = row.get("image")
            if image:
                image_path = Path(image)
                if not image_path.is_absolute():
                    image_path = path.parent / image_path
                image_path = image_path.resolve()
                if not image_path.is_file():
                    raise ValueError(f"Missing image: {image_path}")
                row["image"] = str(image_path)
            row.setdefault("observation", "")
            row.setdefault("instruction", None)
            row.setdefault("metadata", {})
            records.append(row)
    if not records:
        raise ValueError("No prepared records were supplied")
    return records


def build_plan(
    records: list[dict[str, Any]], rules: dict[str, str], *, conditions: list[str] | None = None,
    seed: int = 0, fusion_weight: float = 0.5, keep_observation_clock: bool = False,
    strict_clock: bool = False, cross_episode_shuffle: bool = False, shuffle_pool: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    selected = list(CONDITIONS if conditions is None else conditions)
    if not selected or len(selected) != len(set(selected)) or set(selected) - set(EXTENDED_CONDITIONS):
        raise ValueError(f"Choose unique supported conditions: {EXTENDED_CONDITIONS}")
    if not 0 <= fusion_weight <= 1:
        raise ValueError("fusion_weight must lie in [0, 1]")
    rng = np.random.default_rng(seed)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("instruction") and str(record["instruction"]).strip():
            by_domain[record["domain"]].append(record)
    shuffled: dict[str, dict[str, Any]] = {}
    if cross_episode_shuffle:
        donors: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
        for record in shuffle_pool if shuffle_pool is not None else records:
            instruction = redact_clock(str(record.get("instruction") or "")).strip()
            if instruction and record.get("metadata", {}).get("split") == "train":
                donors[record["domain"]].setdefault((record["trajectory_id"], instruction), record)
        for domain, group in sorted(by_domain.items()):
            domain_donors = list(donors[domain].values())
            for record in group:
                current = redact_clock(record["instruction"]).strip()
                choices = [other for other in domain_donors if other["trajectory_id"] != record["trajectory_id"]
                           and redact_clock(other["instruction"]).strip() != current]
                if choices:
                    shuffled[record["record_id"]] = choices[int(rng.integers(len(choices)))]
    else:
        for domain in sorted(by_domain):
            group = by_domain[domain]
            permutation = rng.permutation(len(group))
            for record, index in zip(group, permutation):
                candidate = group[int(index)]
                if candidate["record_id"] != record["record_id"] and candidate["instruction"].strip() != record["instruction"].strip():
                    shuffled[record["record_id"]] = candidate
    rows: list[dict[str, Any]] = []
    omitted: Counter[str] = Counter()
    clock_redactions = 0
    for record in records:
        raw_observation = str(record.get("observation") or "")
        observation = raw_observation
        if strict_clock and not keep_observation_clock:
            observation, count = _PUBLIC_CLOCK.subn("[clock omitted]", observation)
            clock_redactions += count
        elif record["domain"] == "craftax" and not keep_observation_clock:
            observation, count = re.subn(r"(?<!\w)T:\s*\d+(?:\.\d+)?", "T:[omitted]", observation)
            clock_redactions += count
        instruction = str(record.get("instruction") or "").strip()
        rule = str(rules.get(record["domain"], "")).strip()
        task = str(record.get("metadata", {}).get("global_task") or "").strip()
        image_path = record.get("image")
        shuffled_record = shuffled.get(record["record_id"])
        shuffled_instruction = str(shuffled_record["instruction"]).strip() if shuffled_record else ""
        if strict_clock and not keep_observation_clock:
            instruction, rule, task, shuffled_instruction = map(redact_clock, (instruction, rule, task, shuffled_instruction))
        values: dict[str, tuple[str, str] | None] = {
            "observation_text": ("text", observation) if observation else None,
            "observation_with_rules": ("text", f"Rules:\n{rule}\n\nObservation:\n{observation}") if rule and observation else None,
            "instruction_text": ("text", instruction) if instruction else None,
            "observation_with_instruction": ("text", f"Instruction:\n{instruction}\n\nObservation:\n{observation}") if instruction and observation else None,
            "observation_with_shuffled_instruction": ("text", f"Instruction:\n{shuffled_instruction}\n\nObservation:\n{observation}") if shuffled_instruction and observation else None,
            "observation_with_task": ("text", f"Task:\n{task}\n\nObservation:\n{observation}") if task and observation else None,
            "observation_with_rules_and_instruction": ("text", f"Rules:\n{rule}\n\nInstruction:\n{instruction}\n\nObservation:\n{observation}") if rule and instruction and observation else None,
            "observation_with_rules_and_shuffled_instruction": (
                ("text", f"Rules:\n{rule}\n\nInstruction:\n{shuffled_instruction}\n\nObservation:\n{observation}")
                if rule and shuffled_instruction and observation else None
            ),
            "image": ("image", "") if image_path else None,
            "image_rules_fusion": ("fusion", rule) if image_path and rule else None,
            "image_instruction_fusion": ("fusion", instruction) if image_path and instruction else None,
            "image_shuffled_instruction_fusion": ("fusion", shuffled_instruction) if image_path and shuffled_instruction else None,
        }
        for condition in selected:
            if condition == "rules_text":
                continue
            value = values[condition]
            if value is None:
                omitted[condition] += 1
                continue
            kind, input_text = value
            row = {**record, "row_id": f"{record['record_id']}::{condition}", "condition": condition, "kind": kind,
                   "modality": "image_text_late_fusion" if kind == "fusion" else kind, "input_text": input_text}
            if kind == "fusion":
                row["fusion_weight"] = fusion_weight
            if "shuffled_instruction" in condition:
                row["shuffled_source_record_id"] = shuffled_record["record_id"] if shuffled_record else None
                row["shuffled_instruction"] = shuffled_instruction
            rows.append(row)
    if "rules_text" in selected:
        for domain in sorted({record["domain"] for record in records}):
            text = str(rules.get(domain, "")).strip()
            if not text:
                omitted["rules_text"] += 1
                continue
            rows.append({"row_id": f"rules::{domain}", "record_id": f"rules::{domain}", "domain": domain,
                         "trajectory_id": "__rules__", "step": 0, "condition": "rules_text", "kind": "text", "modality": "text",
                         "observation": "", "instruction": None, "image": None, "metadata": {"anchor": True}, "input_text": text})
    if not rows:
        raise ValueError("No applicable conditions; check available observations, images and instructions")
    texts = list(dict.fromkeys(row["input_text"] for row in rows if row["kind"] in ("text", "fusion")))
    images = list(dict.fromkeys(str(row["image"]) for row in rows if row["kind"] in ("image", "fusion")))
    image_hashes = {path: _digest(Path(path)) for path in images}
    recipe = {"schema_version": 2, "seed": seed, "conditions": selected, "fusion_weight": fusion_weight,
              "keep_observation_clock": keep_observation_clock, "clock_redactions": clock_redactions,
              "strict_clock": strict_clock, "cross_episode_shuffle": cross_episode_shuffle,
              "rows": rows, "image_hashes": image_hashes}
    return {**recipe, "signature": _signature(recipe), "record_count": len(records), "vector_count": len(rows),
            "condition_counts": dict(Counter(row["condition"] for row in rows)), "omitted": dict(omitted),
            "unique_texts": texts, "unique_images": images,
            "notes": ["Image/text combinations are explicit late fusion, not jointly conditioned model inference.",
                      "Shuffled conditions omit fixed points and identical instruction strings; compare on common record IDs.",
                      "The Craftax T: clock mask covers the public source format, not arbitrary timestamps or visual overlays."]}


def execute_plan(plan: dict[str, Any], encoder: Any, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    source_dir = Path(__file__).parent
    producer = {name: _digest(source_dir / name) for name in ("encoder.py", "experiment.py")}
    identity = dict(encoder.identity)
    signature = _signature({"plan": plan["signature"], "model": identity, "producer": producer})
    manifest_path = output_dir / "run.json"
    if manifest_path.exists():
        existing: dict[str, Any] = json.loads(manifest_path.read_text())
        if existing.get("signature") != signature:
            raise ValueError("Output belongs to a different recipe/model/source. Choose a new output directory; keep the cache.")
        if existing.get("complete"):
            verify_run(output_dir)
            return existing
    manifest = {"schema_version": 1, "signature": signature, "plan_signature": plan["signature"], "model": identity,
                "producer_sha256": producer, "complete": False, "record_count": plan["record_count"],
                "vector_count": plan["vector_count"], "condition_counts": plan["condition_counts"],
                "omitted": plan["omitted"], "seed": plan["seed"], "fusion_weight": plan["fusion_weight"],
                "keep_observation_clock": plan["keep_observation_clock"], "clock_redactions": plan["clock_redactions"], "notes": plan["notes"]}
    _write_json(manifest_path, manifest)
    _write_json(output_dir / "preview.json", plan)
    texts, images = plan["unique_texts"], plan["unique_images"]
    text_vectors = dict(zip(texts, encoder.encode_texts(texts))) if texts else {}
    image_vectors = dict(zip(images, encoder.encode_images(images))) if images else {}
    vectors = []
    for row in plan["rows"]:
        if row["kind"] == "text":
            vector = text_vectors[row["input_text"]]
        elif row["kind"] == "image":
            vector = image_vectors[row["image"]]
        else:
            weight = row["fusion_weight"]
            vector = (1 - weight) * image_vectors[row["image"]] + weight * text_vectors[row["input_text"]]
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(vector).all() or norm <= 1e-12:
            raise ValueError("Non-finite or zero embedding/fusion; cannot normalize")
        vectors.append(vector / norm)
    embeddings = np.asarray(vectors, dtype=np.float32)
    if embeddings.shape != (len(plan["rows"]), 1024):
        raise ValueError(f"Expected 1024-D model embeddings, got {embeddings.shape}")
    temporary = output_dir / "embeddings.tmp.npy"
    np.save(temporary, embeddings, allow_pickle=False)
    temporary.replace(output_dir / "embeddings.npy")
    rows_path = output_dir / "rows.jsonl"
    temporary_rows = output_dir / "rows.jsonl.tmp"
    temporary_rows.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in plan["rows"]), encoding="utf-8")
    temporary_rows.replace(rows_path)
    manifest.update(complete=True, embeddings_sha256=_digest(output_dir / "embeddings.npy"), rows_sha256=_digest(rows_path),
                    cache_hits=getattr(encoder, "cache_hits", None), computed=getattr(encoder, "computed", None))
    _write_json(manifest_path, manifest)
    return manifest


def verify_run(output_dir: Path) -> tuple[np.ndarray, list[dict[str, Any]]]:
    manifest = json.loads((output_dir / "run.json").read_text())
    if not manifest.get("complete"):
        raise ValueError("Run is incomplete; resume embed before analysis")
    for name, key in (("embeddings.npy", "embeddings_sha256"), ("rows.jsonl", "rows_sha256")):
        path = output_dir / name
        if not path.is_file() or _digest(path) != manifest.get(key):
            raise ValueError(f"Run artifact checksum mismatch: {name}")
    embeddings = np.load(output_dir / "embeddings.npy", allow_pickle=False)
    rows = [json.loads(line) for line in (output_dir / "rows.jsonl").read_text().splitlines() if line.strip()]
    if embeddings.shape != (len(rows), 1024) or not np.isfinite(embeddings).all():
        raise ValueError("Invalid embeddings shape or values")
    if not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-4):
        raise ValueError("Expected unit-normalized embeddings")
    return embeddings, rows
