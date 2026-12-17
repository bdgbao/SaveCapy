"""Run a repeat checkpoint on an image, using its validation threshold."""
import csv
import hashlib
from functools import lru_cache
from pathlib import Path

import torch
from ultralytics import YOLO, RTDETR

base = Path(__file__).resolve().parents[1] / "experiment"
with (base / "repeat/metrics.csv").open() as stream:
    records = {(r["model"], int(r["percent"])): r for r in csv.DictReader(stream)
               if r["dataset"] == "validation"}


@lru_cache(maxsize=1)
def load(name, pct):
    row = records[name, pct]
    path = base / name / row["checkpoint"]
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu checkpoint {path}. Xem README.md.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"Checkpoint khác phiên bản trong metrics.csv: {path}")
    return (YOLO if name == "YOLOv8" else RTDETR)(str(path))


def predict(name, pct, source):
    model = load(name, pct)
    result = model.predict(source, imgsz=256, device=0 if torch.cuda.is_available() else "cpu",
                           conf=.001, iou=.7, max_det=300, verbose=False)[0]
    return result[result.boxes.conf >= float(records[name, pct]["threshold"])]
