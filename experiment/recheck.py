"""Evaluate fixed confidence thresholds and benchmark six seed-42 checkpoints."""
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from examples import YOLO, RTDETR, root, images
from ranked_samples import score

out = root / "experiment/recheck"
out.mkdir(exist_ok=True)
models = [(name, pct, cls) for name, cls in (("YOLOv8", YOLO), ("RT-DETR", RTDETR))
          for pct in (25, 50, 100)]
settings = dict(imgsz=256, device=0, half=False, iou=.7, verbose=False, batch=1, max_det=300)


def load(spec):
    name, pct, cls = spec
    return cls(str(root / "experiment" / name / "runs" / f"train_{pct}/weights/best.pt"))


def save(filename, rows, out=out):
    with (out / filename).open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def counts(model, paths, floor):
    confidences, hits, total = [], [], 0
    for path in paths:
        result = model.predict(str(path), conf=floor, **settings)[0]
        row = score(result)
        hit = np.zeros(len(result.boxes), dtype=bool)
        hit[row["correct"]] = True
        hits.extend(hit)
        confidences.extend(result.boxes.conf.tolist())
        total += len(row["gt"])
    return np.array(confidences), np.array(hits, dtype=bool), total


def evaluate():
    listing = root / "data/protocol/valid.txt"
    valid = [(listing.parent / line).resolve() for line in listing.read_text().splitlines()]
    external = sorted((root / "data/hydrochoerus_hydrochaeris/train/images").glob("*.jpg"))
    assert (len(valid), len(images), len(external)) == (134, 134, 912)
    rows = []
    for spec in models:
        model = load(spec)
        conf, hit, total = counts(model, valid, .001)
        order = np.argsort(-conf, kind="stable")
        ends = np.r_[np.flatnonzero(np.diff(conf[order])), len(conf)-1]
        best = ends[np.argmax(2 * hit[order].cumsum()[ends] / (total + ends + 1))]
        threshold = float(conf[order][best])
        for dataset, paths in (("validation", valid), ("capybara", images), ("hydrochoerus_hydrochaeris", external)):
            if dataset != "validation":
                conf, hit, total = counts(model, paths, .001)
            keep = conf >= threshold
            tp = int(hit[keep].sum())
            fp = int(keep.sum()) - tp
            rows.append(dict(model=spec[0], percent=spec[1], dataset=dataset, images=len(paths),
                             threshold=threshold, tp=tp, fp=fp, fn=total-tp,
                             precision=tp/max(tp+fp,1), recall=tp/total, f1=2*tp/(tp+fp+total)))
        save("fixed_pr.csv", rows)


def benchmark(models=models, load=load, out=out):
    batch = [cv2.imread(images[i]) for i in np.linspace(0, len(images)-1, 40, dtype=int)]
    raw, summary = [], []
    for rep in range(5):
        offset = rep % len(models)
        for spec in models[offset:] + models[:offset]:
            model = load(spec)
            for frame in batch[:12]:
                model.predict(frame, conf=.001, **settings)
            for idx, frame in enumerate(batch):
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = model.predict(frame, conf=.001, **settings)[0]
                torch.cuda.synchronize()
                raw.append(dict(model=spec[0], percent=spec[1], repeat=rep+1, image=idx,
                                wall=(time.perf_counter()-start)*1000, **result.speed))
            del model
        save("latency_raw.csv", raw, out)
    for name, pct, _ in models:
        selected = [r for r in raw if (r["model"], r["percent"]) == (name,pct)]
        for stage in ("preprocess","inference","postprocess","wall"):
            values = [r[stage] for r in selected]
            summary.append(dict(model=name, percent=pct, stage=stage, samples=len(values),
                                median_ms=np.median(values), p25_ms=np.percentile(values,25),
                                p75_ms=np.percentile(values,75), p95_ms=np.percentile(values,95)))
    save("latency.csv", summary, out)


if __name__ == "__main__":
    evaluate()
    benchmark()
