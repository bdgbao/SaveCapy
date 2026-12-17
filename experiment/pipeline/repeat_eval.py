"""Evaluate, illustrate and benchmark the six repeat runs."""
import csv
import threading
from repeat_train import exp, out, monitor
from evaluate_corrected import evaluate
from recheck import models, benchmark, save, images, settings, score
from ranked_samples import render


def load(spec):
    name, pct, cls = spec
    return cls(str(exp / name / f"runs/repeat/train_{pct}/weights/best.pt"))


if __name__ == "__main__":
    threading.Thread(target=monitor, args=("evaluation_gpu.csv",), daemon=True).start()
    rows = []
    for spec in models:
        name, pct, cls = spec
        runs = exp / name / "runs/repeat"
        records = evaluate(pct, runs, cls, .1 if name == "YOLOv8" else .0001)
        rows.extend(dict(model=name, **record) for record in records)
        save("metrics.csv", rows, out)
        model = load(spec)
        samples = [score(model.predict(path, conf=.25, **settings)[0]) for path in images]
        samples.sort(key=lambda r: (-r["f1"], -r["mean_iou"], r["fp"]+r["fn"], r["image"]))
        render(samples, name, pct, out / f"{name}_{pct}.jpg")
        del model
    benchmark(models, load, out)
