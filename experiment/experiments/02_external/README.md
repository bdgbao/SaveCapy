# Kiểm tra chuyển nguồn · Slide 17

Giữ ngưỡng đã chọn trên FCU validation cho 912 ảnh và 1.061 khung từ nguồn khác. Dùng các dòng hydrochoerus_hydrochaeris trong [metrics.csv](../../repeat/metrics.csv). RT-DETR-L có mAP50–95 cao hơn ở cả ba mức. Tại ngưỡng cố định từ validation, YOLOv8s có F1 cao hơn ở cả ba mức ở lượt 2, đạt 0,920 so với 0,909 ở 100%. Phân bố kích thước khung khác nhau giữa hai bộ nên cần thận trọng khi so sánh trực tiếp.

![Kiểm tra chuyển nguồn · Slide 17](fig_external.png)

[Tái lập từ thư mục gốc](../../README.md) bằng `experiment/.venv/Scripts/python.exe experiment/make_figures.py`.
