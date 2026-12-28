"""Tạo minh họa dự đoán ở mức 100% trên tập kiểm thử nội bộ."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO, RTDETR

root = Path(__file__).resolve().parents[2]
listing = root / "data/protocol/test.txt"
images = [str((listing.parent / row).resolve()) for row in listing.read_text().splitlines() if row]


def ground_truth(image, width, height, label_text=None):
    label = image.parent.parent / "labels" / (image.stem + ".txt")
    boxes = []
    for row in (label.read_text() if label_text is None else label_text).splitlines():
        _, x, y, w, h = map(float, row.split())
        boxes.append([(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height])
    return np.array(boxes).reshape(-1, 4)


def match(predictions, reference):
    remaining = set(range(len(reference)))
    correct = set()
    for index, box in enumerate(predictions):
        if not remaining:
            break
        candidates = sorted(remaining)
        targets = reference[candidates]
        overlap = np.maximum(0, np.minimum(box[2:], targets[:, 2:]) - np.maximum(box[:2], targets[:, :2])).prod(axis=1)
        union = (box[2:]-box[:2]).prod() + (targets[:, 2:]-targets[:, :2]).prod(axis=1) - overlap
        ious = overlap / np.maximum(union, 1e-9)
        best = int(ious.argmax())
        if ious[best] >= 0.5:
            correct.add(index)
            remaining.remove(candidates[best])
    return correct, remaining


def main():
    for name, loader in (("YOLOv8", YOLO), ("RT-DETR", RTDETR)):
        folder = root / "experiment" / name / "runs"
        output = folder / "examples_100"
        output.mkdir(exist_ok=True)
        model = loader(str(folder / "train_100/weights/best.pt"))
        counts = {"correct": 0, "error": 0}
        records = []
        for path in images:
            result = model.predict(path, imgsz=256, conf=0.25, iou=0.70, verbose=False, device=0)[0]
            image = Image.open(path).convert("RGB")
            reference = ground_truth(Path(path), *image.size)
            indices = result.boxes.conf.argsort(descending=True)
            predictions = result.boxes.xyxy[indices].cpu().numpy()
            correct, missed = match(predictions, reference)
            errors = len(predictions) - len(correct)
            kind = "error" if missed or errors else "correct"
            if counts[kind] >= 3:
                continue
            canvas = Image.new("RGB", (image.width * 2, image.height+24), "white")
            for i, title in enumerate(("Ground truth", "Prediction")):
                canvas.paste(image, (i*image.width, 24))
                ImageDraw.Draw(canvas).text((i*image.width+3, 4), title, fill="black")
            draw = ImageDraw.Draw(canvas)
            for i, box in enumerate(reference):
                draw.rectangle(tuple(box + [0,24,0,24]), outline="orange" if i in missed else "lime", width=2)
            for i, box in enumerate(predictions):
                draw.rectangle(tuple(box + [image.width,24,image.width,24]), outline="lime" if i in correct else "red", width=2)
            counts[kind] += 1
            filename = f"{kind}_{counts[kind]}.png"
            canvas.save(output / filename)
            records.append(dict(file=filename, image=str(Path(path).relative_to(root)), TP=len(correct), FP=errors, FN=len(missed)))
            if min(counts.values()) == 3:
                break
        (output / "index.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
