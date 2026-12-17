"""Compare bias warmup against the existing seed-42 RT-DETR-L controls."""
import json
from pathlib import Path
from ultralytics import RTDETR

folder = Path(__file__).resolve().parents[1] / "RT-DETR"
config = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
if __name__ == "__main__":
    for pct in (25, 50):
        model = RTDETR(str(folder / "weights" / config["weights"]))
        model.train(data=str(folder.parents[1] / "data/protocol" / f"primary_{pct}.yaml"),
                    project=str(folder / "runs"), name=f"bias_lr_0001_{pct}", exist_ok=True,
                    warmup_bias_lr=config["train"]["lr0"], **config["train"])
