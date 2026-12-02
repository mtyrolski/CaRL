"""Run independent local embedding ablations after the primary GPU work."""

import json
import os
import subprocess
import sys
from time import sleep, time

from filelock import FileLock

from carl.icl.trajectory_embeddings.encoder import file_digest, write_json
from scripts.supervise_trajectory_geometry import PAIRED, ROOT, SOURCE, STUDY

DEST = STUDY / "runs/ablations"
MECHANICS = "configs/icl/trajectory_embeddings/mechanics.json"
VISUAL = STUDY / "corpus/matched-visual/records.jsonl"


def command(model, source, output, batch, extra):
    return [sys.executable, "-m", "scripts.run_trajectory_geometry", "--model", model,
            "--input", str(source), "--output", str(output), "--device", "cuda", "--batch-size", str(batch),
            "--threads", "2", "--stage", "run", *extra]


def main():
    if any(os.environ.get(key) != value for key, value in {"CARL_CAMPAIGN_MAX_USD": "0", "HF_HUB_OFFLINE": "1",
                                                        "TRANSFORMERS_OFFLINE": "1"}.items()):
        raise ValueError("The embedding ablations require locally cached weights and zero model budget")
    deadline = json.loads((ROOT / "clock.json").read_text())["deadline_epoch"]
    cases = (
        ("qwen_mechanics", "qwen", SOURCE, 12, ("--rules", MECHANICS)),
        ("clipstral_mechanics", "clipstral", SOURCE, 8, ("--rules", MECHANICS)),
        ("clipstral_visual", "clipstral", VISUAL, 4, ("--with-images", "--horizons", "1", "--anchors-per-episode", "32",
                                                     "--figures-output", str(STUDY / "report/visual_explorer"))),
    )
    DEST.mkdir(parents=True, exist_ok=True)
    status_path = DEST / "status.json"
    with FileLock(DEST / ".worker.lock", timeout=0):
        write_json(status_path, {"status": "waiting_for_primary_gpu", "new_model_api_calls": 0})
        while time() < deadline:
            state = json.loads((ROOT / "worker.json").read_text())["status"]
            if state == "embedding_complete":
                break
            if state in {"stopped", "original_window_elapsed"}:
                write_json(status_path, {"status": "primary_gpu_incomplete", "new_model_api_calls": 0})
                return
            sleep(min(15, max(0, deadline - time())))
        if time() >= deadline:
            write_json(status_path, {"status": "study_window_elapsed", "new_model_api_calls": 0})
            return
        for model in ("qwen", "clipstral"):
            receipt = json.loads((ROOT / f"{model}_complete.json").read_text())
            if receipt["sha256"] != file_digest(PAIRED / model / "inference/run.json"):
                raise ValueError(f"Primary inference for {model} changed")
        outcomes = {}
        for name, model, source, batch, extra in cases:
            output = DEST / name
            argv = command(model, source, output, batch, extra)
            remaining = deadline - time()
            if remaining <= 0:
                break
            write_json(status_path, {"status": "running", "active": name, "command": argv, "done": outcomes,
                                     "new_model_api_calls": 0})
            with (DEST / f"{name}.log").open("a", encoding="utf-8") as log:
                try:
                    result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, timeout=remaining, check=False)
                except subprocess.TimeoutExpired:
                    outcomes[name] = {"status": "study_window_elapsed"}
                    break
            manifest = output / "analysis.json"
            if result.returncode == 0 and manifest.is_file():
                outcomes[name] = {"status": "complete", "analysis_sha256": file_digest(manifest)}
            else:
                outcomes[name] = {"status": "failed", "returncode": result.returncode}
        write_json(status_path, {"status": "finished", "done": outcomes, "new_model_api_calls": 0})


if __name__ == "__main__":
    main()
