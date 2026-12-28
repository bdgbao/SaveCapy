# Phân tích lỗi · Slide 19

Lọc FN ở mức 100% trong [CSV lỗi](../../repeat/capybara_box_errors.csv). Chia số bỏ sót cho số khung thật cùng nhóm kích thước hoặc mật độ trong danh sách test. Dùng [phiên bản nhãn gốc](../../repeat/error_labels.txt) cho cả tử số và mẫu số. Nhóm 2–10% có 80 khung, YOLOv8s bỏ sót 36 (45,0%) và RT-DETR-L bỏ sót 18 (22,5%). Hai tiêu chí có thể chồng lấp. Xem [ảnh rà nhãn](../../repeat/review/README.md) và lưu ý về phiên bản nhãn #16 khi tái lập.

![Phân tích lỗi · Slide 19](fig_errors.png)

[Tái lập từ thư mục gốc](../../README.md) bằng `experiment/.venv/Scripts/python.exe experiment/make_figures.py`.
