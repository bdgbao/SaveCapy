"""Reproduce report Table 13 on CPU without modifying labels or run-2 metrics."""
import csv
import os
import sys
from pathlib import Path

from label_versions import ORIGINAL, CORRECTED, IMAGE_16, label16_version, test_annotation


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from ranked_samples import root, images, score
    import numpy as np
    import torch
    sys.path.insert(0, str(root / "demo"))
    from detect_repeat import records, predict
    from demo import render
    from PIL import Image, ImageOps

    torch.set_num_threads(min(4, torch.get_num_threads()))
    label16_version(test_annotation(root).read_text())
    assert len(images) == 134
    folder = root / "experiment/repeat"
    with (folder / "metrics.csv").open(newline="") as stream:
        expected = {(r["model"], int(r["percent"])): r for r in csv.DictReader(stream)
                    if r["dataset"] == "capybara"}
    assert len(records) == 6 and records.keys() == expected.keys()
    rows, grid = [], {}
    example, = [p for p in images if Path(p).name.startswith("632_")]
    with Image.open(example) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB")
    for key, config in records.items():
        name, pct = key
        totals = np.zeros((2, 3), dtype=int)
        for path in images:
            result = predict(name, pct, path)
            if Path(path).stem == IMAGE_16:
                pair = [score(result, label_text=text) for text in (ORIGINAL, CORRECTED)]
            else:
                pair = [score(result)] * 2
            totals += [[r[k] for k in ("tp", "fp", "fn")] for r in pair]
        baseline = expected[key]
        if totals[0].tolist() != [int(baseline[k]) for k in ("tp", "fp", "fn")]:
            raise ValueError(f"Original scores differ from run 2 for {key}: {totals[0]}")
        row = dict(model=name, percent=pct, threshold=config["threshold"])
        for version, (tp, fp, fn) in zip(("original", "corrected"), totals):
            assert tp + fn == 265
            for field, value in zip(("tp", "fp", "fn", "precision", "recall"),
                                    (tp, fp, fn, tp / (tp + fp), tp / (tp + fn))):
                row[f"{version}_{field}"] = value
        rows.append(row)
        boxes = predict(name, pct, photo).boxes
        grid[key] = list(zip(boxes.xyxy.tolist(), boxes.conf.tolist()))
        print(name, pct, totals.tolist(), flush=True)
    with (folder / "label16_comparison.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    render(photo, grid, {}, (2400, 1600)).save(root / "data/demo_results/grid_fcu_632.png")


if __name__ == "__main__":
    main()
