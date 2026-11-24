# Phân công công việc — Capybara Detection

**Hạn hoàn thành: 18/12/2026.** Các deadline dưới đây đều thuộc năm 2026.

- **NHH:** Phụ trách lý thuyết, thiết kế đánh giá, phân tích kết quả và tài liệu; không chạy thực nghiệm.
- **BDGB:** Phụ trách dữ liệu, cài đặt và chạy cả YOLOv8s lẫn RT-DETR-L, xây dựng demo.

| Công việc / Sản phẩm bàn giao | Phụ trách | Deadline |
|---|---|---|
| Viết lý do chọn đề tài, phát biểu bài toán, phạm vi và hình minh họa đầu vào–đầu ra | NHH | 28/11 |
| Tổng hợp lý thuyết YOLOv8 và RT-DETR: pipeline, kiến trúc, loss, điểm khác biệt và tài liệu tham khảo | NHH | 02/12 |
| Tổng hợp, làm sạch dữ liệu; kiểm tra nhãn; chốt train/validation/test và thống kê dataset | BDGB | 03/12 |
| Viết quy tắc kiểm tra nhãn, mô tả dataset từ thống kê BDGB cung cấp; thiết kế đánh giá bằng mAP, Precision, Recall và tốc độ | NHH | 04/12 |
| Cài đặt, fine-tune hai mô hình; chọn cấu hình trên validation; lưu mã nguồn, cấu hình và checkpoint | BDGB | 08/12 |
| Chạy đánh giá chung, khảo sát 25%/50%/100% dữ liệu train; bàn giao bảng số liệu, biểu đồ và ảnh dự đoán đúng/sai | BDGB | 11/12 |
| Phân tích kết quả BDGB cung cấp: so sánh chất lượng–chi phí, lỗi bỏ sót/nhận nhầm, hạn chế và kết luận | NHH | 13/12 |
| Hoàn thiện demo chọn mô hình và dự đoán trên ảnh; viết hướng dẫn cài đặt, chạy lại và demo trong README | BDGB | 14/12 |
| Tổng hợp báo cáo và slide theo bảng tiêu chí; bổ sung trích dẫn, đánh số trang | NHH | 15/12 |
| Kiểm tra tính chính xác của mô tả cài đặt, cấu hình và số liệu trong báo cáo; hoàn thiện mã nguồn trên GitHub | BDGB | 16/12 |
| Rà soát chéo báo cáo, slide; chạy thử demo và luyện hỏi đáp | NHH + BDGB | 17/12 |
| Chốt phiên bản, kiểm tra đầy đủ tài liệu và nộp bài | NHH + BDGB | 18/12 |

**Quy ước:** Hai mô hình dùng chung tập dữ liệu và quy trình đánh giá; không dùng test để chỉnh mô hình. BDGB bàn giao kết quả kèm cấu hình để NHH phân tích mà không cần chạy lại. Phạm vi chính gồm hai mô hình, chưa bao gồm baseline zero-shot.
