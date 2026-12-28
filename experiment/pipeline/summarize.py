"""Tổng hợp các tệp metrics.json đã sinh sau khi đánh giá."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
rows = []
for folder in ("YOLOv8", "RT-DETR"):
    for percent in (25, 50, 100):
        for split in ("test", "external"):
            file = root / folder / "runs" / f"{split}_{percent}" / "metrics.json"
            result = json.loads(file.read_text(encoding="utf-8"))
            metrics = result["metrics"]
            speed = result["milliseconds_per_image"]
            rows.append({
                "model": folder, "train_percent": percent, "split": split,
                "precision": metrics["metrics/precision(B)"], "recall": metrics["metrics/recall(B)"],
                "mAP50": metrics["metrics/mAP50(B)"], "mAP50_95": metrics["metrics/mAP50-95(B)"],
                "inference_ms": speed["inference"], "postprocess_ms": speed["postprocess"],
                "preprocess_ms": speed["preprocess"], "inference_fps": 1000 / speed["inference"],
            })
with (root / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for axis, split in zip(axes, ("test", "external")):
    for folder in ("YOLOv8", "RT-DETR"):
        series = [r for r in rows if r["model"] == folder and r["split"] == split]
        axis.plot([r["train_percent"] for r in series], [r["mAP50_95"] for r in series],
                  marker="o", label=folder)
    axis.set(title=split, xlabel="Dữ liệu huấn luyện (%)", xticks=[25, 50, 100], ylim=(0, 1))
    axis.legend()
axes[0].set_ylabel("mAP50–95")
fig.tight_layout()
fig.savefig(root / "comparison.png", dpi=180)

report = [
    "# Kết quả thực nghiệm phát hiện capybara",
    "",
    "**Kết quả chính ở [lượt 2](repeat/RESULTS.md).** Bảng dưới lưu lượt đầu trước điều chỉnh warmup. Xem [đối chứng RT-DETR-L](RT-DETR/corrected/RESULTS.md) để so sánh hai lượt.",
    "",
    "Sáu lượt tinh chỉnh độc lập dùng seed 42. Nhóm chọn từng checkpoint trên tập validation nội bộ rồi đánh giá trên 134 ảnh kiểm thử và 912 ảnh ngoài.",
    "",
    "Bảng dưới đây lưu phép đo ban đầu. P/R dùng ngưỡng F1 của từng tập đánh giá và tốc độ lấy từ một lượt chạy. Xem [kết quả kiểm tra lại](recheck/RESULTS.md) để lấy P/R tại ngưỡng chọn trên tập validation, phân bố độ trễ và đối chứng tốc độ học của bias khi bắt đầu warmup.",
    "",
    "| Mô hình | Train | Tập đánh giá | Precision | Recall | mAP50 | mAP50–95 | Suy luận (ms/ảnh) |",
    "|---|---:|---|---:|---:|---:|---:|---:|",
]
for row in rows:
    split_label = "capybara" if row["split"] == "test" else "hydrochoerus_hydrochaeris"
    report.append(
        f'| {row["model"]} | {row["train_percent"]}% | {split_label} | '
        f'{row["precision"]:.3f} | {row["recall"]:.3f} | {row["mAP50"]:.3f} | '
        f'{row["mAP50_95"]:.3f} | {row["inference_ms"]:.2f} |'
    )
report.extend([
    "",
    "Tốc độ trong bảng là thời gian suy luận do Ultralytics đo trên RTX 5050 Laptop GPU, batch 1, FP32. Thời gian tiền xử lý và hậu xử lý được ghi riêng trong comparison.csv.",
    "",
    "Các điểm số áp dụng cho ngân sách 10 epoch và cấu hình đã lưu. Mức 50% và 100% có nhóm trạm camera vắng mặt ở mức 25%. Khung bao ở tập ngoài thường lớn hơn và tất cả ảnh ngoài đều có ít nhất một capybara.",
    "",
    "Biểu đồ lượt đầu được tạo cục bộ bằng pipeline/summarize.py.",
])
(root / "RESULTS.md").write_text("\n".join(report) + "\n", encoding="utf-8")
