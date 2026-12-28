"""Build the follow-up report from the recorded measurements."""
import csv
from pathlib import Path

exp = Path(__file__).resolve().parents[1]
out = exp / "recheck"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
            *["| " + " | ".join(map(str, row)) + " |" for row in rows], ""]


def main():
    lines = ["# Kiểm tra lại sáu checkpoint", "", "## Đối chứng tốc độ học của bias khi bắt đầu warmup", "",
             "RT-DETR-L, seed 42, 10 epoch, cùng trọng số COCO và cấu hình. Chỉ thay warmup_bias_lr từ 0.1 xuống 0.0001. Bảng lấy epoch đạt mAP50–95 cao nhất trên validation trong từng lượt. Mỗi cấu hình chỉ có một seed, deterministic=false.", ""]
    rows = []
    for pct in (25, 50):
        for lr, prefix in ((.1, "train"), (.0001, "bias_lr_0001")):
            history = read(exp / "RT-DETR/runs" / f"{prefix}_{pct}" / "results.csv")
            assert len(history) == 10
            best = max(history, key=lambda r: float(r["metrics/mAP50-95(B)"]))
            rows.append([pct, lr, best["epoch"], best["metrics/mAP50(B)"], best["metrics/mAP50-95(B)"]])
    lines += table(["Train (%)","Warmup bias LR","Epoch","mAP50","mAP50–95"],rows)
    for baseline, variant in zip(rows[::2], rows[1::2]):
        delta = float(variant[-1]) - float(baseline[-1])
        lines.append(f"- RT-DETR-L {baseline[0]}%: chênh lệch mAP50–95 validation {delta:+.4f} khi hạ warmup_bias_lr.")
    lines.append("")
    lines += ["## Precision và recall với ngưỡng cố định", "",
              "Với từng checkpoint gốc, chọn ngưỡng confidence cho F1 cao nhất trên 134 ảnh validation (nếu hòa, lấy ngưỡng cao hơn). Áp dụng nguyên ngưỡng đó cho cả hai bộ test. Dự đoán FP32, batch 1, imgsz 256, confidence đầu vào 0.001, max_det 300, NMS IoU 0.70 cho YOLO. Ghép một-một theo confidence giảm dần với nhãn còn lại có IoU cao nhất, yêu cầu IoU ≥ 0.50. P/R tính từ tổng TP/FP/FN trên toàn tập.", ""]
    rows = read(out / "fixed_pr.csv")
    assert len(rows) == 18
    lines += table(["Mô hình","Train (%)","Tập","Ngưỡng","TP","FP","FN","P","R","F1"],
                   [[r["model"],r["percent"],r["dataset"],format(float(r["threshold"]),".8g"),
                     r["tp"],r["fp"],r["fn"],*[format(float(r[k]),".3f") for k in ("precision","recall","f1")]] for r in rows])
    lines += ["## Thời gian chạy", "",
              "Chọn 40 ảnh cách đều theo thứ tự test capybara, đọc sẵn vào RAM. Năm lượt cho mỗi checkpoint, xoay thứ tự mô hình giữa các lượt. Trước mỗi lượt đo, nhóm chạy inference warmup trên 12 ảnh. Cùng thiết bị CUDA 0, batch 1, FP32, imgsz 256. Wall đo từ đầu đến cuối lệnh predict, đồng bộ CUDA, loại thời gian đọc ảnh và nạp checkpoint. Mỗi phân vị tổng hợp 200 quan sát của một checkpoint. Đơn vị ms/ảnh.", ""]
    rows = read(out / "latency.csv")
    assert len(rows) == 24
    lines += table(["Mô hình","Train (%)","Giai đoạn","P25","Trung vị","P75","P95"],
                   [[r["model"],r["percent"],r["stage"],*[format(float(r[k]),".2f") for k in ("p25_ms","median_ms","p75_ms","p95_ms")]] for r in rows])
    lines += ["## Ảnh minh họa", "",
              "Ảnh dùng confidence 0.25, tham số iou=0.70 (NMS cho YOLO) và IoU khớp nhãn 0.50. RT-DETR dùng dự đoán end-to-end. Xếp hạng trên 134 ảnh capybara. Mỗi bảng gồm 5 ảnh tốt nhất và 5 ảnh kém nhất.", ""]
    for name in ("YOLOv8","RT-DETR"):
        for pct in (25,50,100):
            lines.append(f"- {name} {pct}% (local: ranked_samples/{name}_{pct}.jpg)")
    (out / "RESULTS.md").write_text("\n".join(lines)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()

