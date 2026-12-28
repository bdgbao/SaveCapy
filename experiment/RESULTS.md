# Kết quả thực nghiệm phát hiện capybara

**Kết quả chính ở [lượt 2](repeat/RESULTS.md).** Bảng dưới lưu lượt đầu trước điều chỉnh warmup. Xem [đối chứng RT-DETR-L](RT-DETR/corrected/RESULTS.md) để so sánh hai lượt.

Sáu lượt tinh chỉnh độc lập dùng seed 42. Nhóm chọn từng checkpoint trên tập validation nội bộ rồi đánh giá trên 134 ảnh kiểm thử và 912 ảnh ngoài.

Bảng dưới đây lưu phép đo ban đầu. P/R dùng ngưỡng F1 của từng tập đánh giá và tốc độ lấy từ một lượt chạy. Xem [kết quả kiểm tra lại](recheck/RESULTS.md) để lấy P/R tại ngưỡng chọn trên tập validation, phân bố độ trễ và đối chứng tốc độ học của bias khi bắt đầu warmup.

| Mô hình | Train | Tập đánh giá | Precision | Recall | mAP50 | mAP50–95 | Suy luận (ms/ảnh) |
|---|---:|---|---:|---:|---:|---:|---:|
| YOLOv8 | 25% | capybara | 0.887 | 0.721 | 0.806 | 0.485 | 32.64 |
| YOLOv8 | 25% | hydrochoerus_hydrochaeris | 0.904 | 0.918 | 0.935 | 0.687 | 29.38 |
| YOLOv8 | 50% | capybara | 0.884 | 0.805 | 0.840 | 0.491 | 38.93 |
| YOLOv8 | 50% | hydrochoerus_hydrochaeris | 0.928 | 0.930 | 0.953 | 0.698 | 31.46 |
| YOLOv8 | 100% | capybara | 0.830 | 0.823 | 0.862 | 0.525 | 12.59 |
| YOLOv8 | 100% | hydrochoerus_hydrochaeris | 0.927 | 0.926 | 0.957 | 0.732 | 13.76 |
| RT-DETR | 25% | capybara | 0.007 | 0.925 | 0.056 | 0.030 | 32.12 |
| RT-DETR | 25% | hydrochoerus_hydrochaeris | 0.005 | 0.986 | 0.059 | 0.043 | 77.29 |
| RT-DETR | 50% | capybara | 0.083 | 0.487 | 0.085 | 0.048 | 46.31 |
| RT-DETR | 50% | hydrochoerus_hydrochaeris | 0.085 | 0.539 | 0.087 | 0.065 | 48.12 |
| RT-DETR | 100% | capybara | 0.818 | 0.758 | 0.758 | 0.457 | 46.27 |
| RT-DETR | 100% | hydrochoerus_hydrochaeris | 0.873 | 0.906 | 0.902 | 0.687 | 41.76 |

Tốc độ trong bảng là thời gian suy luận do Ultralytics đo trên RTX 5050 Laptop GPU, batch 1, FP32. Thời gian tiền xử lý và hậu xử lý được ghi riêng trong comparison.csv.

Các điểm số áp dụng cho ngân sách 10 epoch và cấu hình đã lưu. Mức 50% và 100% có nhóm trạm camera vắng mặt ở mức 25%. Khung bao ở tập ngoài thường lớn hơn và tất cả ảnh ngoài đều có ít nhất một capybara.

Biểu đồ lượt đầu được tạo cục bộ bằng pipeline/summarize.py.
