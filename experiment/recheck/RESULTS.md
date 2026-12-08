# Kiểm tra lại sáu checkpoint

## Đối chứng learning rate

RT-DETR-L, seed 42, 10 epoch, cùng trọng số COCO và cấu hình. Chỉ thay warmup_bias_lr từ 0.1 xuống 0.0001. Bảng lấy epoch đạt mAP50–95 cao nhất trên validation trong từng lượt. Mỗi cấu hình chỉ có một seed, deterministic=false.

| Train (%) | Warmup bias LR | Epoch | mAP50 | mAP50–95 |
|---|---|---|---|---|
| 25 | 0.1 | 3 | 0.05775 | 0.03477 |
| 25 | 0.0001 | 8 | 0.79399 | 0.46875 |
| 50 | 0.1 | 10 | 0.07966 | 0.0467 |
| 50 | 0.0001 | 8 | 0.79754 | 0.48395 |

- RT-DETR-L 25%: chênh lệch mAP50–95 validation +0.4340 khi hạ warmup_bias_lr.
- RT-DETR-L 50%: chênh lệch mAP50–95 validation +0.4372 khi hạ warmup_bias_lr.

## Precision và recall với ngưỡng cố định

Với từng checkpoint gốc, chọn ngưỡng confidence cho F1 cao nhất trên 134 ảnh validation (nếu hòa, lấy ngưỡng cao hơn). Áp dụng nguyên ngưỡng đó cho cả hai bộ test. Dự đoán FP32, batch 1, imgsz 256, confidence đầu vào 0.001, max_det 300, NMS IoU 0.70 cho YOLO. Ghép một-một theo confidence giảm dần với nhãn còn lại có IoU cao nhất, yêu cầu IoU ≥ 0.50. P/R tính từ tổng TP/FP/FN trên toàn tập.

| Mô hình | Train (%) | Tập | Ngưỡng | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv8 | 25 | validation | 0.39234662 | 176 | 34 | 80 | 0.838 | 0.688 | 0.755 |
| YOLOv8 | 25 | capybara | 0.39234662 | 196 | 43 | 69 | 0.820 | 0.740 | 0.778 |
| YOLOv8 | 25 | hydrochoerus_hydrochaeris | 0.39234662 | 985 | 136 | 76 | 0.879 | 0.928 | 0.903 |
| YOLOv8 | 50 | validation | 0.55380386 | 169 | 20 | 87 | 0.894 | 0.660 | 0.760 |
| YOLOv8 | 50 | capybara | 0.55380386 | 187 | 23 | 78 | 0.890 | 0.706 | 0.787 |
| YOLOv8 | 50 | hydrochoerus_hydrochaeris | 0.55380386 | 995 | 102 | 66 | 0.907 | 0.938 | 0.922 |
| YOLOv8 | 100 | validation | 0.42622036 | 182 | 28 | 74 | 0.867 | 0.711 | 0.781 |
| YOLOv8 | 100 | capybara | 0.42622036 | 207 | 24 | 58 | 0.896 | 0.781 | 0.835 |
| YOLOv8 | 100 | hydrochoerus_hydrochaeris | 0.42622036 | 1010 | 151 | 51 | 0.870 | 0.952 | 0.909 |
| RT-DETR | 25 | validation | 0.21045855 | 47 | 630 | 209 | 0.069 | 0.184 | 0.101 |
| RT-DETR | 25 | capybara | 0.21045855 | 49 | 634 | 216 | 0.072 | 0.185 | 0.103 |
| RT-DETR | 25 | hydrochoerus_hydrochaeris | 0.21045855 | 351 | 6380 | 710 | 0.052 | 0.331 | 0.090 |
| RT-DETR | 50 | validation | 0.33088061 | 121 | 1172 | 135 | 0.094 | 0.473 | 0.156 |
| RT-DETR | 50 | capybara | 0.33088061 | 124 | 1320 | 141 | 0.086 | 0.468 | 0.145 |
| RT-DETR | 50 | hydrochoerus_hydrochaeris | 0.33088061 | 762 | 10360 | 299 | 0.069 | 0.718 | 0.125 |
| RT-DETR | 100 | validation | 0.64108407 | 175 | 41 | 81 | 0.810 | 0.684 | 0.742 |
| RT-DETR | 100 | capybara | 0.64108407 | 201 | 49 | 64 | 0.804 | 0.758 | 0.781 |
| RT-DETR | 100 | hydrochoerus_hydrochaeris | 0.64108407 | 996 | 273 | 65 | 0.785 | 0.939 | 0.855 |

## Thời gian chạy

Chọn 40 ảnh cách đều theo thứ tự test capybara, đọc sẵn vào RAM. Năm lượt cho mỗi checkpoint, xoay thứ tự mô hình giữa các lượt. Mỗi lượt khởi động bằng 12 ảnh trước khi đo. Cùng thiết bị CUDA 0, batch 1, FP32, imgsz 256. Wall đo từ đầu đến cuối lệnh predict, đồng bộ CUDA, loại thời gian đọc ảnh và nạp checkpoint. Mỗi phân vị tổng hợp 200 quan sát của một checkpoint. Đơn vị ms/ảnh.

| Mô hình | Train (%) | Giai đoạn | P25 | Trung vị | P75 | P95 |
|---|---|---|---|---|---|---|
| YOLOv8 | 25 | preprocess | 0.31 | 0.33 | 0.51 | 0.77 |
| YOLOv8 | 25 | inference | 6.44 | 6.87 | 7.66 | 12.50 |
| YOLOv8 | 25 | postprocess | 1.04 | 1.12 | 1.34 | 2.21 |
| YOLOv8 | 25 | wall | 8.36 | 8.81 | 9.91 | 15.66 |
| YOLOv8 | 50 | preprocess | 0.32 | 0.34 | 0.51 | 0.78 |
| YOLOv8 | 50 | inference | 6.20 | 6.60 | 7.63 | 13.07 |
| YOLOv8 | 50 | postprocess | 1.03 | 1.12 | 1.33 | 2.05 |
| YOLOv8 | 50 | wall | 8.05 | 8.62 | 9.78 | 15.76 |
| YOLOv8 | 100 | preprocess | 0.32 | 0.34 | 0.41 | 0.68 |
| YOLOv8 | 100 | inference | 6.25 | 6.72 | 7.48 | 11.72 |
| YOLOv8 | 100 | postprocess | 1.01 | 1.10 | 1.28 | 2.14 |
| YOLOv8 | 100 | wall | 8.13 | 8.67 | 9.68 | 14.39 |
| RT-DETR | 25 | preprocess | 0.29 | 0.30 | 0.38 | 0.60 |
| RT-DETR | 25 | inference | 25.13 | 26.38 | 28.11 | 30.95 |
| RT-DETR | 25 | postprocess | 0.39 | 0.40 | 0.47 | 0.71 |
| RT-DETR | 25 | wall | 26.33 | 27.58 | 29.36 | 32.38 |
| RT-DETR | 50 | preprocess | 0.29 | 0.31 | 0.39 | 0.63 |
| RT-DETR | 50 | inference | 25.02 | 26.17 | 27.90 | 30.31 |
| RT-DETR | 50 | postprocess | 0.39 | 0.40 | 0.46 | 0.77 |
| RT-DETR | 50 | wall | 26.22 | 27.40 | 29.22 | 31.63 |
| RT-DETR | 100 | preprocess | 0.29 | 0.31 | 0.39 | 0.58 |
| RT-DETR | 100 | inference | 24.90 | 26.33 | 28.03 | 30.58 |
| RT-DETR | 100 | postprocess | 0.39 | 0.41 | 0.50 | 0.78 |
| RT-DETR | 100 | wall | 26.15 | 27.68 | 29.51 | 32.07 |

## Ảnh minh họa

Ảnh dùng confidence 0.25, tham số iou=0.70 (NMS cho YOLO) và IoU khớp nhãn 0.50. RT-DETR dùng dự đoán end-to-end. Xếp hạng trên 134 ảnh capybara. Mỗi bảng gồm 5 ảnh tốt nhất và 5 ảnh kém nhất.

- [YOLOv8 25%](../ranked_samples/YOLOv8_25.jpg)
- [YOLOv8 50%](../ranked_samples/YOLOv8_50.jpg)
- [YOLOv8 100%](../ranked_samples/YOLOv8_100.jpg)
- [RT-DETR 25%](../ranked_samples/RT-DETR_25.jpg)
- [RT-DETR 50%](../ranked_samples/RT-DETR_50.jpg)
- [RT-DETR 100%](../ranked_samples/RT-DETR_100.jpg)
