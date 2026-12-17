"""Evaluate only the newly trained RT-DETR-L checkpoints."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from recheck import counts, images, root, RTDETR

folder = root / "experiment/RT-DETR"
runs = folder / "runs/corrected"
out = folder / "corrected"
protocol = root / "data/protocol"
external = root / "data/hydrochoerus_hydrochaeris"


def evaluate(pct, runs=runs, model_class=RTDETR, bias_lr=.0001):
    folder = runs.parents[1]
    train = runs / f"train_{pct}"
    weights = train / "weights/best.pt"
    args = yaml.safe_load((train / "args.yaml").read_text(encoding="utf8"))
    dataset = protocol / f"primary_{pct}.yaml"
    config = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
    expected = dict(config["train"], warmup_bias_lr=bias_lr, device=str(config["train"]["device"]), data=str(dataset))
    for key, value in expected.items():
        if args[key] != value:
            raise ValueError((key, args[key], value))
    with (train / "results.csv").open() as stream:
        history = list(csv.DictReader(stream))
    assert [int(r["epoch"]) for r in history] == list(range(1, 11))
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    model = model_class(str(weights))
    valid = [(protocol / line).resolve() for line in (protocol / "valid.txt").read_text().splitlines()]
    outside = sorted((external / "train/images").glob("*.jpg"))
    assert (len(valid), len(images), len(outside)) == (134, 134, 912)
    conf, hit, total = counts(model, valid, .001)
    assert total == 256
    order = np.argsort(-conf, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(conf[order])), len(conf)-1]
    best = ends[np.argmax(2 * hit[order].cumsum()[ends] / (total + ends + 1))]
    threshold = float(conf[order][best])
    rows = []
    for name, paths, spec, split, boxes in (
        ("validation", valid, dataset, "val", 256),
        ("capybara", images, dataset, "test", 265),
        ("hydrochoerus_hydrochaeris", outside, external / "external_eval.yaml", "val", 1061),
    ):
        if name != "validation":
            conf, hit, total = counts(model, paths, .001)
        assert total == boxes
        keep = conf >= threshold
        tp = int(hit[keep].sum())
        predicted = int(keep.sum())
        metrics = model_class(str(weights)).val(data=str(spec), split=split, imgsz=256, batch=1,
            device=0, workers=0, conf=.001, iou=.7, max_det=300, plots=False,
            project=str(runs), name=f"{name}_{pct}", exist_ok=True)
        assert int(metrics.nt_per_class.sum()) == boxes
        rows.append(dict(percent=pct, dataset=name, images=len(paths), threshold=threshold,
                         tp=tp, fp=predicted-tp, fn=total-tp, precision=tp/max(1,predicted),
                         recall=tp/total, f1=2*tp/(predicted+total), map50=metrics.box.map50,
                         map50_95=metrics.box.map, checkpoint=str(weights.relative_to(folder).as_posix()),
                         sha256=digest))
    return rows


if __name__ == "__main__":
    out.mkdir(exist_ok=True)
    rows = []
    for pct in (25, 50, 100):
        rows.extend(evaluate(pct))
        with (out / "metrics.csv").open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# RT-DETR-L với warmup_bias_lr = 0.0001", "",
             "Ba lượt huấn luyện độc lập từ rtdetr-l.pt (COCO), seed 42, AdamW, lr0 0.0001, warmup 1 epoch, 10 epoch, batch 8, ảnh 256 px, FP32. Các tập train lồng nhau gồm 778, 1.556 và 3.111 ảnh. Mỗi mức dùng best.pt của chính lượt mới.", "",
             "Chọn ngưỡng tối đa F1 trên 134 ảnh validation capybara, ưu tiên ngưỡng cao hơn khi hòa. Giữ nguyên ngưỡng cho cả hai bộ test. Ghép một-một theo confidence giảm dần ở IoU ≥ 0.50. Tính mAP riêng bằng Ultralytics val với conf 0.001, batch 1. Tập ngoài gồm toàn bộ 912 ảnh của hydrochoerus_hydrochaeris.", "",
             "| Train | Tập | Ngưỡng | P | R | F1 | mAP50 | mAP50–95 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        values = [row[k] for k in ("threshold","precision","recall","f1","map50","map50_95")]
        lines.append(f"| {row['percent']}% | {row['dataset']} | " + " | ".join(f"{v:.4f}" for v in values) + " |")
    lines.extend(["", "[Số đếm, ngưỡng đầy đủ và SHA-256 từng checkpoint](metrics.csv).",
                  "", "Từ thư mục gốc chạy hai lệnh theo thứ tự với thư mục runs/corrected mới. Lệnh huấn luyện dừng nếu thư mục train đích đã tồn tại.", "",
                  "```powershell", "experiment/.venv/Scripts/python.exe experiment/RT-DETR/train_corrected.py",
                  "experiment/.venv/Scripts/python.exe experiment/pipeline/evaluate_corrected.py", "```"])
    (out / "RESULTS.md").write_text("\n".join(lines)+"\n", encoding="utf8")

