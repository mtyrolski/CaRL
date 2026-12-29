"""Analyse each verified local model as soon as its GPU pass finishes."""

import json
import os
import subprocess
import sys
from time import sleep, time

from filelock import FileLock

from carl.icl.trajectory_embeddings.encoder import file_digest, write_json
from scripts.supervise_trajectory_geometry import PAIRED, ROOT, SOURCE, STUDY


def main() -> None:
    if os.environ.get("CARL_CAMPAIGN_MAX_USD") != "0" or os.environ.get("HF_HUB_OFFLINE") != "1":
        raise ValueError("Post-processing requires the offline, zero-budget environment")
    deadline = json.loads((ROOT / "clock.json").read_text())["deadline_epoch"]
    report = STUDY / "report"
    analysed = []
    with FileLock(ROOT / "evaluation.lock", timeout=0):
        for model in ("qwen", "clipstral"):
            receipt = ROOT / f"{model}_complete.json"
            while not receipt.is_file() and time() < deadline:
                worker = json.loads((ROOT / "worker.json").read_text())
                if worker["status"] in ("stopped", "original_window_elapsed"):
                    write_json(ROOT / "evaluation.json", {"status": worker["status"], "analysed": analysed})
                    return
                sleep(min(15, max(0, deadline - time())))
            if not receipt.is_file() or time() >= deadline:
                write_json(ROOT / "evaluation.json", {"status": "original_window_elapsed", "analysed": analysed})
                return
            manifest = PAIRED / model / "inference/run.json"
            if json.loads(receipt.read_text())["sha256"] != file_digest(manifest):
                raise ValueError(f"Completed {model} manifest changed")
            write_json(ROOT / "evaluation.json", {"status": "analysing", "model": model, "analysed": analysed})
            command = [sys.executable, "-m", "scripts.run_trajectory_geometry", "--model", model,
                       "--stage", "analyse", "--input", str(SOURCE), "--output", str(PAIRED / model),
                       "--figures-output", str(report / "explorer")]
            subprocess.run(command, timeout=max(1, deadline - time()), check=True)
            analysed.append(model)
            subprocess.run([sys.executable, "-m", "scripts.report_trajectory_geometry", "--core", str(PAIRED),
                            "--output", str(report)], timeout=max(1, deadline - time()), check=True)
        write_json(ROOT / "evaluation.json", {"status": "complete", "analysed": analysed, "new_model_api_calls": 0})


if __name__ == "__main__":
    main()
