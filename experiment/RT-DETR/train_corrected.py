"""Train the three RT-DETR-L subsets with identical bias warmup."""
import json
from pathlib import Path
from ultralytics import RTDETR

folder = Path(__file__).resolve().parent
runs = folder / "runs" / "corrected"
config = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
config["train"]["warmup_bias_lr"] = 0.0001

if __name__ == "__main__":
    for pct in (25, 50, 100):
        dest = runs / f"train_{pct}"
        if dest.exists():
            raise FileExistsError(dest)
        model = RTDETR(str(folder / "weights" / config["weights"]))
        model.train(data=str(folder.parents[1] / "data/protocol" / f"primary_{pct}.yaml"),
                    project=str(runs), name=dest.name, **config["train"])
        del model
