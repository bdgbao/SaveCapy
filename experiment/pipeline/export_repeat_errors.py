"""Export unmatched boxes for the primary test at frozen validation thresholds."""
import csv
import hashlib
import numpy as np
from label_versions import label16_version, test_annotation
from repeat_eval import load, models, images, settings, score, out

version = label16_version(test_annotation(out.parents[1]).read_text())
with (out / "metrics.csv").open() as stream:
    metrics = list(csv.DictReader(stream))
errors = []
for spec in models:
    name, pct, _ = spec
    record = next(r for r in metrics if r["model"] == name and int(r["percent"]) == pct and r["dataset"] == "capybara")
    weights = out.parent / name / record["checkpoint"]
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == record["sha256"]
    model = load(spec)
    threshold = float(record["threshold"])
    tp = fp = fn = 0
    for path in images:
        result = model.predict(path, conf=.001, **settings)[0]
        result = result[result.boxes.conf >= threshold]
        row = score(result)
        tp += row["tp"]
        fp += row["fp"]
        fn += row["fn"]
        for kind, boxes, others in (("FP", row["pred"], row["gt"]), ("FN", row["gt"], row["pred"])):
            for idx, box in enumerate(boxes):
                if (idx in row["correct"] if kind == "FP" else idx not in row["missed"]):
                    continue
                overlaps = []
                for other in others:
                    area = np.maximum(0, np.minimum(box[2:],other[2:])-np.maximum(box[:2],other[:2])).prod()
                    union = (box[2]-box[0])*(box[3]-box[1])+(other[2]-other[0])*(other[3]-other[1])-area
                    overlaps.append(area / union)
                errors.append([name,pct,row["image"],kind,idx, *box,
                               float(result.boxes.conf[idx]) if kind=="FP" else "",threshold,max(overlaps,default=0)])
    print(name,pct,tp,fp,fn,flush=True)
    assert [tp,fp,fn] == [int(record[k]) for k in ("tp","fp","fn")]
with (out / "capybara_box_errors.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow("model percent image error index x1 y1 x2 y2 confidence threshold max_iou".split())
    writer.writerows(errors)
(out / "error_labels.txt").write_text(version + "\n", encoding="utf8")
