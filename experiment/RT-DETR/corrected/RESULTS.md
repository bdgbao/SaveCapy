# RT-DETR-L với warmup_bias_lr = 0.0001

Ba lượt huấn luyện độc lập từ rtdetr-l.pt (COCO), seed 42, AdamW, lr0 0.0001, warmup 1 epoch, 10 epoch, batch 8, ảnh 256 px, FP32. Các tập train lồng nhau gồm 778, 1.556 và 3.111 ảnh. Mỗi mức dùng best.pt của chính lượt mới.

Chọn ngưỡng tối đa F1 trên 134 ảnh validation capybara, ưu tiên ngưỡng cao hơn khi hòa. Giữ nguyên ngưỡng cho cả hai bộ test. Ghép một-một theo confidence giảm dần ở IoU ≥ 0.50. Tính mAP riêng bằng Ultralytics val với conf 0.001, batch 1. Tập ngoài gồm toàn bộ 912 ảnh của hydrochoerus_hydrochaeris.

| Train | Tập | Ngưỡng | P | R | F1 | mAP50 | mAP50–95 |
|---|---|---:|---:|---:|---:|---:|---:|
| 25% | validation | 0.6818 | 0.8498 | 0.7070 | 0.7719 | 0.7911 | 0.4791 |
| 25% | capybara | 0.6818 | 0.8843 | 0.8075 | 0.8442 | 0.8605 | 0.4863 |
| 25% | hydrochoerus_hydrochaeris | 0.6818 | 0.8774 | 0.9576 | 0.9157 | 0.9490 | 0.7477 |
| 50% | validation | 0.6270 | 0.8520 | 0.7422 | 0.7933 | 0.8127 | 0.4837 |
| 50% | capybara | 0.6270 | 0.8824 | 0.7925 | 0.8350 | 0.8436 | 0.5051 |
| 50% | hydrochoerus_hydrochaeris | 0.6270 | 0.8499 | 0.9661 | 0.9043 | 0.9507 | 0.7543 |
| 100% | validation | 0.5875 | 0.8783 | 0.7891 | 0.8313 | 0.8351 | 0.4988 |
| 100% | capybara | 0.5875 | 0.8502 | 0.8566 | 0.8534 | 0.8640 | 0.5304 |
| 100% | hydrochoerus_hydrochaeris | 0.5875 | 0.8332 | 0.9651 | 0.8943 | 0.9529 | 0.7619 |

[Số đếm, ngưỡng đầy đủ và SHA-256 từng checkpoint](metrics.csv).

Từ thư mục gốc chạy hai lệnh theo thứ tự với thư mục runs/corrected mới. Lệnh huấn luyện dừng nếu thư mục train đích đã tồn tại.

```powershell
experiment/.venv/Scripts/python.exe experiment/RT-DETR/train_corrected.py
experiment/.venv/Scripts/python.exe experiment/pipeline/evaluate_corrected.py
```
