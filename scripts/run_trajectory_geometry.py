"""Run the zero-paid, matched-anchor trajectory embedding experiment."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from filelock import FileLock

from carl.icl.trajectory_embeddings.encoder import ClipstralEncoder, file_digest, write_json
from carl.icl.trajectory_embeddings.experiment import build_plan, execute_plan, load_records, redact_clock, verify_run
from carl.icl.trajectory_embeddings.geometry import (
    HORIZONS,
    IMAGE_CONDITIONS,
    TEXT_CONDITIONS,
    baseline_vectors,
    choose_support,
    pool_windows,
)

STUDY = Path("analysis/icl/trajectory_embeddings")
RULES = Path("configs/icl/trajectory_embeddings/rules.json")


def encoder_for(args):
    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    weights = args.weights or STUDY / "weights" / args.model
    options = dict(device=args.device, batch_size=args.batch_size, max_text_tokens=args.max_text_tokens, model_path=weights)
    if args.model == "qwen":
        from carl.icl.trajectory_embeddings.qwen import QwenEncoder

        return QwenEncoder(args.cache / "qwen", threads=args.threads, **options)
    encoder = ClipstralEncoder(args.cache / "clipstral", image_size=args.image_size, offline=True, **options)
    encoder.identity.update(batch_size=args.batch_size, torch_threads=args.threads, batching="sorted_by_character_length_v1")
    return encoder


def seal(path, value):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"This output belongs to another study selection: {path}")
    else:
        write_json(path, value)


def analyse(args, selection, support):
    from carl.icl.trajectory_embeddings.geometry_visual import render_geometry

    vectors, rows = verify_run(args.output / "inference")
    if args.dedup_anchors:
        obs = {row["record_id"]: row for row in support}
        seen, windows = set(), {}
        for key in sorted(selection["windows"], key=lambda key: (obs[key]["domain"], obs[key]["trajectory_id"], obs[key]["step"])):
            row = obs[key]
            identity = (row["domain"], row["trajectory_id"], redact_clock(row["observation"]).strip())
            if identity not in seen:
                seen.add(identity)
                windows[key] = selection["windows"][key]
        selection = selection | {"windows": windows}
    windows = {k: pool_windows(vectors, rows, selection, k, pooling=args.pooling) for k in selection["horizons"]}
    title = {"qwen": "Qwen3-Embedding-0.6B", "clipstral": "Clipstral"}[args.model]
    figures = args.figures_output or (args.analysis_output or args.output) / "figures"
    render_geometry(title, windows, figures)
    compare_horizons(args, windows)
    measure(args, selection, support, windows)


def compare_horizons(args, windows):
    from carl.icl.trajectory_embeddings.geometry_metrics import GeometryScope, evaluate_geometry

    base_vectors, base_rows = windows[1]
    singles = {(row["condition"], row["record_id"]): vector for row, vector in zip(base_rows, base_vectors, strict=True)}
    root = (args.analysis_output or args.output) / "matched_horizons"
    counts = {}
    for k, (values, rows) in windows.items():
        if k == 1:
            continue
        vectors, metadata, scopes = [], [], []
        for condition in ("observation_text", "observation_with_task", "observation_with_instruction"):
            left, right = f"{condition}_k1", f"{condition}_k{k}"
            known = 0
            for vector, row in zip(values, rows, strict=True):
                if row["condition"] != condition:
                    continue
                base = singles.get((condition, row["record_id"]))
                if base is None:
                    continue
                # The single frame borrows only the comparison mask. Both arms exclude the same potentially overlapping galleries.
                vectors.extend((base, vector))
                metadata.extend((row | {"condition": left, "metadata": row["metadata"] | {"encoded_history_length": 1}},
                                 row | {"condition": right, "metadata": row["metadata"] | {"encoded_history_length": k}}))
                known += 1
            if known:
                scopes.append(GeometryScope(condition, (left, right), baseline=left))
                counts.setdefault(str(k), {})[condition] = known
        if scopes:
            evaluate_geometry(np.stack(vectors), metadata, root / f"k{k}", scopes=scopes, seed=args.seed)
    write_json(root / "manifest.json", {"aligned_anchors": counts, "gallery_rule": "Both arms use the longer window's overlap mask",
                                       "reference_horizon": 1, "external_model_calls": 0})


def measure(args, selection, support, windows=None):
    from carl.icl.trajectory_embeddings.geometry_metrics import GeometryScope, evaluate_geometry

    root = args.analysis_output or args.output
    comparisons = {}
    sources = {domain: baseline_vectors(support, domain) for domain in sorted({row["domain"] for row in support})}
    for k in selection["horizons"]:
        baseline = {domain: {name: pool_windows(embeddings, baseline_rows, selection, k, pooling=args.pooling)
                             for name, (embeddings, baseline_rows) in data.items()} for domain, data in sources.items()}
        output = root / "metrics" / f"k{k}"
        output.mkdir(parents=True, exist_ok=True)
        comparisons[str(k)] = {}
        for domain, data in baseline.items():
            blocks = list(data.values())
            if windows is not None:
                values, metadata = windows[k]
                chosen = [index for index, row in enumerate(metadata) if row["domain"] == domain]
                if chosen:
                    blocks.insert(0, (values[chosen], [metadata[index] for index in chosen]))
            blocks = [(vectors, rows) for vectors, rows in blocks if len(rows)]
            if not blocks:
                continue
            dimension = max(vectors.shape[1] for vectors, _ in blocks)
            # Zero padding only aligns storage. No cross-model or cross-baseline distances are taken.
            stacked = np.concatenate([np.pad(vectors, ((0, 0), (0, dimension - vectors.shape[1]))) for vectors, _ in blocks])
            combined = [row for _, rows in blocks for row in rows]
            present = {row["condition"] for row in combined}
            definitions = {"public_state": (*TEXT_CONDITIONS[:3], "symbolic_state", "tfidf"),
                           "intent_control": (*TEXT_CONDITIONS, "symbolic_state", "tfidf"),
                           "images": ("observation_text", *IMAGE_CONDITIONS[:2]),
                           "image_intent": ("observation_text", "observation_with_instruction", *IMAGE_CONDITIONS)}
            scopes = []
            if "observation_text" not in present:
                names = tuple(name for name in ("symbolic_state", "tfidf") if name in present)
                scopes.append(GeometryScope("public_state_baselines", names, baseline=names[0], domain=domain))
            else:
                scopes = [GeometryScope(name, tuple(item for item in conditions if item in present),
                                        baseline="observation_text", domain=domain)
                          for name, conditions in definitions.items()
                          if (name != "intent_control" or "observation_with_instruction" in present)
                          and (name != "images" or "image" in present)
                          and (name != "image_intent" or "image_instruction_fusion" in present)]
            gallery = {"semantic_query_split": "development", "semantic_gallery_split": "train"} if args.train_gallery else {}
            evaluate_geometry(stacked, combined, output / domain, scopes=scopes, seed=args.seed, **gallery)
            comparisons[str(k)][domain] = {"anchors": len({row["record_id"] for row in combined}), "vectors": len(combined)}
    inference = args.output / "inference/run.json"
    metrics = {str(path.relative_to(root)): file_digest(path) for path in sorted((root / "metrics").glob("k*/*/geometry_*.csv"))}
    write_json(root / "analysis.json", {"balanced_scopes": comparisons, "window_pooling": args.pooling,
                                       "selection_sha256": file_digest(args.output / "selection.json"),
                                       "inference_manifest_sha256": file_digest(inference) if inference.is_file() else None,
                                       "metrics_csv_sha256": metrics, "train_gallery": args.train_gallery,
                                       "dedup_anchors": args.dedup_anchors, "external_model_calls": 0})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("qwen", "clipstral", "baselines"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--analysis-output", type=Path, help="Separate destination for an analysis ablation")
    parser.add_argument("--figures-output", type=Path, help="Write the model to a shared interactive explorer")
    parser.add_argument("--input", type=Path, default=STUDY / "corpus/records.jsonl")
    parser.add_argument("--donors", type=Path, default=STUDY / "corpus/shuffle_donors.jsonl")
    parser.add_argument("--rules", type=Path, default=RULES)
    parser.add_argument("--cache", type=Path, default=STUDY / "cache")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--stage", choices=("dry-run", "embed", "analyse", "run", "baselines"), default="run")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--max-text-tokens", type=int, default=2048)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--with-images", action="store_true", help="Add Clipstral's paired visual controls")
    parser.add_argument("--conditions", nargs="+", choices=(*TEXT_CONDITIONS, *IMAGE_CONDITIONS))
    parser.add_argument("--train-gallery", action="store_true", help="Restrict semantic retrieval to development queries and eligible train gallery")
    parser.add_argument("--dedup-anchors", action="store_true", help="Keep the first occurrence of identical public anchor text in each episode")
    parser.add_argument("--support-budget", type=int, default=1600)
    parser.add_argument("--anchors-per-episode", type=int, default=16)
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    parser.add_argument("--pooling", choices=("mean", "recency"), default="mean")
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    if os.environ.get("CARL_CAMPAIGN_MAX_USD") != "0" or os.environ.get("HF_HUB_OFFLINE") != "1":
        parser.error("The experiment requires CARL_CAMPAIGN_MAX_USD=0 and offline local model loading")
    if (args.model == "baselines") != (args.stage == "baselines"):
        parser.error("The baseline route requires --model baselines --stage baselines")
    if args.model != "clipstral" and (args.with_images or set(args.conditions or ()) & set(IMAGE_CONDITIONS)):
        parser.error("The Qwen embedding checkpoint accepts texts")
    if (args.dedup_anchors or args.train_gallery or args.pooling != "mean") and not args.analysis_output:
        parser.error("Provide --analysis-output so an ablation has its own output directory")
    if args.dedup_anchors and args.stage not in ("analyse", "run"):
        parser.error("Anchor deduplication is an analysis sensitivity")
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output / ".geometry.lock", timeout=0):
        records = load_records([args.input])
        donors = load_records([args.donors])
        support, selection = choose_support(records, anchors_per_episode=args.anchors_per_episode,
                                            support_budget=args.support_budget, horizons=tuple(args.horizons))
        condition_names = args.conditions or [*TEXT_CONDITIONS, *(IMAGE_CONDITIONS if args.with_images else ())]
        plan = build_plan(support, json.loads(args.rules.read_text()), conditions=condition_names,
                          seed=args.seed, strict_clock=True, cross_episode_shuffle=True, shuffle_pool=donors)
        seal(args.output / "selection.json", selection | {"input_sha256": file_digest(args.input),
                                                          "donors_sha256": file_digest(args.donors),
                                                          "plan_sha256": plan["signature"], "new_model_api_calls": 0})
        brief = {key: selection[key] for key in ("anchor_count", "support_count", "anchors_by_domain", "anchors_with_history")}
        print(json.dumps(brief | {"conditions": plan["condition_counts"], "unique_texts": len(plan["unique_texts"]),
                                 "unique_images": len(plan["unique_images"])}), flush=True)
        if args.stage == "dry-run":
            write_json(args.output / "preview.json", plan)
            return
        if args.stage == "baselines":
            measure(args, selection, support)
            return
        if args.stage in ("embed", "run"):
            timing = args.output / "inference_timing.json"
            started = perf_counter()
            model = encoder_for(args)
            inputs = plan if args.model == "qwen" else plan | {"unique_texts": sorted(plan["unique_texts"], key=len)}
            manifest = execute_plan(inputs, model, args.output / "inference")
            if not timing.exists():
                write_json(timing, {"elapsed_seconds": perf_counter() - started, "manifest_signature": manifest["signature"],
                                    "unique_inputs_computed": manifest["computed"], "local_cache_hits": manifest["cache_hits"],
                                    "external_model_calls": 0})
            print(json.dumps({"completed": manifest["complete"], "computed": manifest["computed"], "external_model_calls": 0}), flush=True)
            del model
        if args.stage in ("analyse", "run"):
            inference = json.loads((args.output / "inference/run.json").read_text())
            if inference["plan_signature"] != plan["signature"]:
                raise ValueError("The analysed vectors came from a different checked observation plan")
            analyse(args, selection, support)


if __name__ == "__main__":
    main()
