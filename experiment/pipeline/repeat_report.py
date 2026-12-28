"""Verify repeat artifacts and report metrics."""
import csv
import hashlib
import statistics
from repeat_train import exp, out


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


metrics = read(out / "metrics.csv")
timing = read(out / "latency_raw.csv")
assert len(metrics) == 18 and len(timing) == 1200
lines = ["# Huấn luyện và đánh giá lại hai mô hình", "",
         "Seed 42, 10 epoch, batch 8, AdamW, lr0 0.0001, ảnh 256 px, FP32, deterministic=false. Giữ warmup_bias_lr 0.1 cho YOLOv8s và 0.0001 cho RT-DETR-L theo cấu hình từng mô hình ở lượt trước. Mỗi mức khởi tạo lại từ COCO.", "",
         "Chọn ngưỡng tối đa F1 trên validation (134 ảnh), ghép một-một theo confidence giảm dần với IoU ≥ 0.50. Dùng cùng ngưỡng cho capybara (134 ảnh test) và hydrochoerus_hydrochaeris (912 ảnh). mAP lấy từ val với conf 0.001. NMS IoU 0.70 cho YOLO. Nhấn vào tên mô hình để xem 5 ảnh tốt nhất và 5 ảnh kém nhất tại confidence 0.25.", "",
         "| Mô hình | Train | Tập | Ngưỡng | P | R | F1 | mAP50 | mAP50–95 |","|---|---|---|---:|---:|---:|---:|---:|---:|"]
history = []
speed = ["", "## Thời gian", "",
         "Train lấy thời gian tích lũy đến cuối epoch 10. Đo predict batch 1 trên 40 ảnh capybara đọc sẵn, 5 lượt xoay thứ tự, inference warmup trên 12 ảnh mỗi lượt, đồng bộ CUDA. Inference chỉ tính suy luận. Predict bao gồm cả tiền xử lý và hậu xử lý.", "",
         "| Mô hình | Train | Train (s) | Inference P50 (ms) | Inference P95 (ms) | Predict P50 (ms) |", "|---|---|---:|---:|---:|---:|"]
for name in ("YOLOv8","RT-DETR"):
    for pct in ("25","50","100"):
        def subset(rows):
            return [r for r in rows if r["model"]==name and r["percent"]==pct]
        part = subset(metrics)
        assert len(part)==3 and len({r["threshold"] for r in part})==1
        folder = exp / name / "runs/repeat" / f"train_{pct}"
        digest = hashlib.sha256((folder / "weights/best.pt").read_bytes()).hexdigest()
        assert {r["sha256"] for r in part}=={digest}
        picture = f"{name}_{pct}.jpg"
        assert (out / picture).is_file()
        for r in part:
            values = [float(r[k]) for k in ("threshold","precision","recall","f1","map50","map50_95")]
            lines.append(f"| [{name}]({picture}) | {pct}% | {r['dataset']} | " + " | ".join(f"{v:.4f}" for v in values)+" |")
        epochs = read(folder / "results.csv")
        assert [int(r["epoch"]) for r in epochs] == list(range(1, 11))
        history.extend((name, pct, r["epoch"], r["time"], r["metrics/mAP50-95(B)"]) for r in epochs)
        seconds = float(epochs[-1]["time"])
        observations = subset(timing)
        assert len({(r["repeat"],r["image"]) for r in observations})==200
        infer = sorted(float(r["inference"]) for r in observations)
        wall = statistics.median(float(r["wall"]) for r in observations)
        speed.append(f"| {name} | {pct}% | {seconds:.1f} | {statistics.median(infer):.2f} | {infer[189]*.95+infer[190]*.05:.2f} | {wall:.2f} |")
with (out / "train_times.csv").open("w", newline="", encoding="utf8") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["model", "percent", "epoch", "elapsed_seconds", "val_map50_95"])
    writer.writerows(history)
lines += speed
for filename in ("telemetry.csv","evaluation_gpu.csv"):
    records = read(out / filename)
    ac = sum(r["AC"]=="1" for r in records)
    lines.extend(["",f"[{filename}]({filename}) ghi nhận nguồn AC ở {ac}/{len(records)} lần lấy mẫu, nhiệt độ GPU tối đa {max(int(r['temp_C']) for r in records)} °C."])
lines.extend(["", "[Thời gian và mAP50–95 validation từng epoch](train_times.csv) · [Đối chiếu ảnh 16 của lượt công bố](label16_comparison.csv)", "", "[Chỉ số và SHA-256](metrics.csv) · [Thời gian chi tiết](latency.csv) · [Dữ liệu đo](latency_raw.csv)", "",
              "Xem [hướng dẫn tái lập](../README.md) để chuẩn bị đúng phiên bản nhãn và thư mục train mới trước khi chạy.", "", "```powershell",
              "experiment/.venv/Scripts/python.exe experiment/pipeline/repeat_train.py",
              "experiment/.venv/Scripts/python.exe experiment/pipeline/repeat_eval.py",
              "experiment/.venv/Scripts/python.exe experiment/pipeline/repeat_report.py", "```"])
(out / "RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf8")
