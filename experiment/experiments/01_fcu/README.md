# Kiểm thử FCU · Slide 16

Đánh giá trên 134 ảnh và 265 khung. Dùng các dòng capybara trong [metrics.csv](../../repeat/metrics.csv). Ở 100%, YOLOv8s phát hiện 194 con, RT-DETR-L phát hiện 224 con. Chênh lệch mAP50–95 làm tròn là 0,001. RT-DETR-L có F1 cao hơn ở cả ba mức trên FCU test trong lượt 2, đạt 0,858 so với 0,812 ở 100%.

![Kiểm thử FCU · Slide 16](fig_test.png)

[Tái lập từ thư mục gốc](../../README.md) bằng `experiment/.venv/Scripts/python.exe experiment/make_figures.py`.
