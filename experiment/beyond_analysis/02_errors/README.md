# Phân tích lỗi · Slide 21

Lọc FN ở mức 100% trong [CSV lỗi](../../repeat/capybara_box_errors.csv). Chia số bỏ sót cho số khung thật cùng nhóm kích thước hoặc mật độ trong danh sách test. Dùng [phiên bản nhãn gốc](../../repeat/error_labels.txt) cho cả tử số và mẫu số. Nhóm 2–10% có 80 khung, YOLOv8s bỏ sót 36 (45,0%) và RT-DETR-L bỏ sót 18 (22,5%). Trong [sáu ảnh có khung nhỏ](../../repeat/small_boxes_100.csv), riêng 212, 304 và 321 có 17/20 khung dưới 2%. [Đối chiếu theo cùng nhãn](../../repeat/paired_detections.csv) cho thấy 190 khung cả hai cùng phát hiện, 34 chỉ RT-DETR-L phát hiện, 4 chỉ YOLOv8s phát hiện và 37 cùng bị bỏ sót ở mức 100%. Xem [ảnh rà nhãn](../../repeat/review/README.md) và lưu ý về phiên bản nhãn #16 khi tái lập.

![Phân tích lỗi · Slide 21](fig_errors.png)

[Tái lập từ thư mục gốc](../../README.md) bằng `experiment/.venv/Scripts/python.exe experiment/make_figures.py`.
