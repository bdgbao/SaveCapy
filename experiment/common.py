from pathlib import Path
import argparse
import json
import os
import subprocess
import sys

import torch
from ultralytics import RTDETR, YOLO
import ultralytics


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXPERIMENT = ROOT / "experiment"


def run(folder):
    parser = argparse.ArgumentParser()
    parser.add_argument("--percent", type=int, choices=[25, 50, 100], nargs="+", default=[25, 50, 100])
    args = parser.parse_args()
    config = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
    model_class = YOLO if config["architecture"] == "YOLOv8s" else RTDETR
    weights = folder / "weights"
    weights.mkdir(exist_ok=True)
    os.chdir(weights)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the experiment configuration")
    (folder / "requirements-lock.txt").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    versions = {"torch": torch.__version__, "ultralytics": ultralytics.__version__,
                "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda}
    (folder / "environment.json").write_text(json.dumps(versions, indent=2))
    for percent in args.percent:
        dataset = DATA / "protocol" / f"primary_{percent}.yaml"
        directory = folder / "runs" / f"train_{percent}"
        best = directory / "weights" / "best.pt"
        last = directory / "weights" / "last.pt"
        done = directory / "training-complete.txt"
        if not done.exists():
            resume = False
            if last.exists():
                checkpoint = torch.load(last, map_location="cpu", weights_only=False)
                resume = checkpoint.get("optimizer") is not None and checkpoint["epoch"] >= 0
                finished = checkpoint["epoch"] == -1 and best.exists()
                del checkpoint
            else:
                finished = False
            if not finished:
                model = model_class(str(last if resume else weights / config["weights"]))
                model.train(data=str(dataset), project=str(directory.parent), name=directory.name,
                            exist_ok=True, resume=resume, **config["train"])
                del model
                torch.cuda.empty_cache()
            if not best.is_file():
                raise RuntimeError(f"Missing checkpoint: {best}")
            done.write_text(best.name)
        for split, spec in [("test", dataset), ("external", DATA / "hydrochoerus_hydrochaeris" / "external_eval.yaml")]:
            dest = folder / "runs" / f"{split}_{percent}"
            result_file = dest / "metrics.json"
            if result_file.exists():
                continue
            result = model_class(str(best)).val(data=str(spec), split="test" if split=="test" else "val",
                imgsz=config["train"]["imgsz"], batch=1, device=0, workers=0, half=False,
                conf=0.001, plots=True, project=str(dest.parent), name=dest.name, exist_ok=True)
            report = {"percent": percent, "split": split, "checkpoint": str(best.relative_to(ROOT)),
                      "metrics": result.results_dict, "milliseconds_per_image": result.speed}
            result_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
