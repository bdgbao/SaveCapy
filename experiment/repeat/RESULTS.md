# Huấn luyện và đánh giá lại hai mô hình

Seed 42, 10 epoch, batch 8, AdamW, lr0 0.0001, ảnh 256 px, FP32, deterministic=false. Giữ warmup_bias_lr 0.1 cho YOLOv8s và 0.0001 cho RT-DETR-L theo cấu hình từng mô hình ở lượt trước. Mỗi mức khởi tạo lại từ COCO.

Chọn ngưỡng tối đa F1 trên validation (134 ảnh), ghép một-một theo confidence giảm dần với IoU ≥ 0.50. Dùng cùng ngưỡng cho capybara (134 ảnh test) và hydrochoerus_hydrochaeris (912 ảnh). mAP lấy từ val với conf 0.001. NMS IoU 0.70 cho YOLO. Nhấn vào tên mô hình để xem 5 ảnh tốt nhất và 5 ảnh kém nhất tại confidence 0.25.

| Mô hình | Train | Tập | Ngưỡng | P | R | F1 | mAP50 | mAP50–95 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| [YOLOv8](YOLOv8_25.jpg) | 25% | validation | 0.3513 | 0.8161 | 0.7109 | 0.7599 | 0.8308 | 0.4843 |
| [YOLOv8](YOLOv8_25.jpg) | 25% | capybara | 0.3513 | 0.8038 | 0.7887 | 0.7962 | 0.8239 | 0.4815 |
| [YOLOv8](YOLOv8_25.jpg) | 25% | hydrochoerus_hydrochaeris | 0.3513 | 0.8509 | 0.9359 | 0.8914 | 0.9372 | 0.6715 |
| [YOLOv8](YOLOv8_50.jpg) | 50% | validation | 0.4555 | 0.8775 | 0.6992 | 0.7783 | 0.7902 | 0.4705 |
| [YOLOv8](YOLOv8_50.jpg) | 50% | capybara | 0.4555 | 0.9087 | 0.7509 | 0.8223 | 0.8270 | 0.4917 |
| [YOLOv8](YOLOv8_50.jpg) | 50% | hydrochoerus_hydrochaeris | 0.4555 | 0.8826 | 0.9491 | 0.9146 | 0.9532 | 0.6957 |
| [YOLOv8](YOLOv8_100.jpg) | 100% | validation | 0.6025 | 0.9043 | 0.6641 | 0.7658 | 0.8321 | 0.4981 |
| [YOLOv8](YOLOv8_100.jpg) | 100% | capybara | 0.6025 | 0.9108 | 0.7321 | 0.8117 | 0.8590 | 0.5273 |
| [YOLOv8](YOLOv8_100.jpg) | 100% | hydrochoerus_hydrochaeris | 0.6025 | 0.9127 | 0.9265 | 0.9196 | 0.9527 | 0.7257 |
| [RT-DETR](RT-DETR_25.jpg) | 25% | validation | 0.5742 | 0.7920 | 0.7734 | 0.7826 | 0.8036 | 0.4865 |
| [RT-DETR](RT-DETR_25.jpg) | 25% | capybara | 0.5742 | 0.8488 | 0.8264 | 0.8375 | 0.8520 | 0.4882 |
| [RT-DETR](RT-DETR_25.jpg) | 25% | hydrochoerus_hydrochaeris | 0.5742 | 0.8301 | 0.9350 | 0.8794 | 0.9328 | 0.7321 |
| [RT-DETR](RT-DETR_50.jpg) | 50% | validation | 0.6591 | 0.8626 | 0.7109 | 0.7794 | 0.7969 | 0.4812 |
| [RT-DETR](RT-DETR_50.jpg) | 50% | capybara | 0.6591 | 0.8857 | 0.8189 | 0.8510 | 0.8623 | 0.5142 |
| [RT-DETR](RT-DETR_50.jpg) | 50% | hydrochoerus_hydrochaeris | 0.6591 | 0.8604 | 0.9642 | 0.9093 | 0.9519 | 0.7509 |
| [RT-DETR](RT-DETR_100.jpg) | 100% | validation | 0.6316 | 0.8491 | 0.7695 | 0.8074 | 0.8317 | 0.5014 |
| [RT-DETR](RT-DETR_100.jpg) | 100% | capybara | 0.6316 | 0.8716 | 0.8453 | 0.8582 | 0.8663 | 0.5279 |
| [RT-DETR](RT-DETR_100.jpg) | 100% | hydrochoerus_hydrochaeris | 0.6316 | 0.8589 | 0.9642 | 0.9085 | 0.9485 | 0.7512 |

## Thời gian

Train lấy thời gian tích lũy đến cuối epoch 10. Đo predict batch 1 trên 40 ảnh capybara đọc sẵn, 5 lượt xoay thứ tự, inference warmup trên 12 ảnh mỗi lượt, đồng bộ CUDA. Inference chỉ tính suy luận. Predict bao gồm cả tiền xử lý và hậu xử lý.

| Mô hình | Train | Train (s) | Inference P50 (ms) | Inference P95 (ms) | Predict P50 (ms) |
|---|---|---:|---:|---:|---:|
| YOLOv8 | 25% | 59.1 | 5.87 | 9.85 | 7.44 |
| YOLOv8 | 50% | 114.1 | 5.98 | 12.80 | 7.58 |
| YOLOv8 | 100% | 234.6 | 6.19 | 12.96 | 7.88 |
| RT-DETR | 25% | 353.3 | 22.51 | 35.98 | 23.78 |
| RT-DETR | 50% | 716.1 | 20.85 | 27.65 | 21.82 |
| RT-DETR | 100% | 1304.2 | 19.98 | 24.78 | 20.93 |

[telemetry.csv](telemetry.csv) ghi nhận nguồn AC ở 188/188 lần lấy mẫu, nhiệt độ GPU tối đa 90 °C.

[evaluation_gpu.csv](evaluation_gpu.csv) ghi nhận nguồn AC ở 30/30 lần lấy mẫu, nhiệt độ GPU tối đa 87 °C.

[Thời gian và mAP50–95 validation từng epoch](train_times.csv) · [Đối chiếu ảnh 16 của lượt công bố](label16_comparison.csv)

[Chỉ số và SHA-256](metrics.csv) · [Thời gian chi tiết](latency.csv) · [Dữ liệu đo](latency_raw.csv)

Xem [hướng dẫn tái lập](../README.md) để chuẩn bị đúng phiên bản nhãn và thư mục train mới trước khi chạy.

```powershell
experiment/.venv/Scripts/python.exe experiment/pipeline/repeat_train.py
experiment/.venv/Scripts/python.exe experiment/pipeline/repeat_eval.py
experiment/.venv/Scripts/python.exe experiment/pipeline/repeat_report.py
```
