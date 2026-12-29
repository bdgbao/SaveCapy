# Tự kiểm tra theo tiêu chí và chuẩn bị hỏi đáp

Bản ôn tập theo [báo cáo](../report/report.pdf) và [25 slide](slides.pdf). Các con số trong cột thứ hai là trọng số tiêu chí, không phải điểm chấm.

Xem thêm [lời thoại và câu hỏi chi tiết](SPEAKER_NOTES.md).

## 1. Đối chiếu tiêu chí

| Tiêu chí | Trọng số | Bằng chứng | Nội dung cần nắm |
|---|---:|---|---|
| 1. Động cơ | 5 | §1.1, slide 3 | Ứng dụng tiềm năng và giới hạn triển khai |
| 2.1 Bài toán | 15 | §1.2–1.3, slide 4–5 | Đầu vào, đầu ra, trường hợp tập rỗng |
| 2.2 Minh họa | 5 | Hình 1, slide 6 | Phân biệt nhãn chuẩn và dự đoán |
| 3. Phương pháp | 30 | §2, slide 7–11 | Label assignment, hàm mất mát, NMS, khởi tạo từ COCO |
| 4.1 Dữ liệu | 10 | §3.1–3.5, slide 12–13 | Chia nhóm, nhãn ảnh 16, ảnh không chứa capybara |
| 4.2 Độ đo | 10 | §3.6, slide 14 | Ngưỡng F1, IoU ghép và NMS |
| 4.3 Kết quả | 5 | §4.1–4.7, slide 15–22 | Độ biến thiên, chi phí và lỗi |
| 4.4 Demo | 5 | §4.8–4.9, slide 23 | Thử ảnh 632, xuất lưới PNG, giải thích mã đánh giá |
| 5. Kết luận | 5 | §5, slide 24 | Ưu điểm, hạn chế và giới hạn của hai lần chạy |
| 6. Slide | 5 | 25 trang | Phân biệt số đo tại máy với số tham khảo COCO |
| 7. Hỏi đáp | 5 | Mục 2 | Trả lời theo phiên bản nhãn đã công bố |

## 2. Câu hỏi dự kiến và ý trả lời

Dùng kết quả chính của lượt 2, trừ khi câu hỏi yêu cầu đối chứng.

**Vì sao chọn YOLOv8s và RT-DETR-L?** Đại diện cho hai cách thiết kế khác nhau trong cùng nhóm thời gian thực: dự đoán dày đặc rồi lọc bằng NMS (YOLOv8s) và dự đoán tập hợp bằng query, ghép một-một, không NMS (RT-DETR-L). Cùng nhóm tốc độ nên so được chất lượng và chi phí.

**NMS khác ghép một–một thế nào?** YOLOv8s dùng NMS IoU 0,70 để loại dự đoán trùng trong cả đánh giá và demo. RT-DETR-L dùng Hungarian khi huấn luyện để ghép mỗi nhãn với một query. IoU 0,50 là ngưỡng ghép khi chấm P/R của cả hai mô hình.

**mAP, mAP@0.5 và mAP@0.5:0.95 nghĩa là gì?** AP là diện tích dưới đường Precision–Recall (nội suy 101 điểm kiểu COCO); mAP@0.5 coi đúng khi IoU ≥ 0,5; mAP@0.5:0.95 lấy trung bình từ 0,5 đến 0,95 nên phạt sai số vị trí. Một lớp nên mAP bằng AP của lớp đó. mAP dùng đường cong từ ngưỡng confidence ban đầu 0,001. P/R được tính tại ngưỡng đã chọn trên validation.

**Chống rò rỉ dữ liệu thế nào?** Chia theo ảnh gốc: các biến thể tăng cường của cùng một ảnh gốc ở cùng một tập. Đã kiểm trên danh sách chia: 627 tên ảnh gốc ở train, 134 ở valid, 134 ở test, không có ảnh gốc nào xuất hiện ở hai tập. Ngưỡng confidence chọn trên validation và giữ nguyên cho test và bộ ngoài; test không dùng để chỉnh mô hình. Bộ ngoài Hydrochoerus là nguồn khác hẳn, không dùng khi huấn luyện.

**Vì sao chưa thể kết luận mô hình nào thắng trên FCU?** Ở mức 100%, mAP50–95 là 0,527 và 0,528. Hai lượt cùng seed chưa đủ đánh giá độ ổn định của chênh lệch nhỏ. Trên bộ ngoài RT-DETR-L có mAP50–95 cao hơn ở cả ba mức trong cả hai lượt.

**Vì sao chọn epoch tốt nhất theo mAP rồi lại tối ưu F1?** Fitness bằng mAP50–95 validation giúp chọn checkpoint qua nhiều mức IoU. F1 giúp chọn ngưỡng cho checkpoint đó. Cả hai bước đều dùng validation. Ở 100%, hai mô hình đạt cực đại tại epoch cuối, chưa đủ bằng chứng đã hội tụ.

**F1 trên hai tập cho thấy gì?** Ở lượt 2, F1 cao hơn thuộc về RT-DETR-L trên FCU test và YOLOv8s trên bộ ngoài ở cả ba mức. Trên bộ ngoài, YOLOv8s có ít hơn 74 FP và nhiều hơn 40 FN ở mức 100%.

**Chênh lệch 30 TP có nghĩa gì?** Ở 100% trên FCU test, 190 khung cả hai cùng phát hiện đúng, 34 chỉ RT-DETR-L phát hiện đúng, 4 chỉ YOLOv8s phát hiện đúng và 37 cả hai cùng bỏ sót. Có 17/20 khung nhỏ nằm trong ba ảnh đông cá thể.

**Lượng dữ liệu ảnh hưởng thế nào?** Từ 25% lên 100%, mAP@0.5:0.95 trên test tăng khoảng 0,046 (YOLOv8s) và 0,040 (RT-DETR-L). Cùng 10 epoch, số batch tăng từ 980 qua 1.950 đến 3.890. Số bước tối ưu tăng theo. Mức 50% và 100% có thêm 470 ảnh trạm bẫy ảnh mà 25% không có, trong khi test không có loại ảnh này.

**Sai ở đâu?** Khi dùng toàn bộ tập train, YOLOv8s và RT-DETR-L bỏ sót 19/20 và 13/20 cá thể nhỏ dưới 2% diện tích ảnh. Với nhóm ít nhất 4 con, số bỏ sót là 41/88 và 25/88. Chưa tách được ảnh hưởng riêng của kích thước và mật độ.

**Có sửa nhãn test không?** Giữ đủ 134 ảnh. Sau lượt 2, nhóm mở rộng một khung ở ảnh 16 và chấm lại sáu cấu hình, giữ nguyên ngưỡng. Ba cấu hình tăng 1 TP. Bảng 13 ghi kết quả chấm lại, các bảng chính giữ nhãn gốc. Ảnh 632 không sửa.

**Cấu hình hai mô hình có công bằng không?** Cùng dữ liệu, 10 epoch, ảnh 256, batch 8, AdamW, lr0 1e-4, seed 42, FP32. Điểm không đối xứng: `warmup_bias_lr` của RT-DETR-L hạ xuống 1e-4 vì mặc định 0,1 làm huấn luyện sụp ở 25% và 50% dữ liệu; YOLOv8s giữ 0,1 và chưa có lượt đối chứng. Nêu rõ đây là hạn chế.

**Tốc độ đo thế nào, có tin được số ms không?** Cùng phiên, batch 1, 40 ảnh, 5 lượt xoay thứ tự, inference warmup trên 12 ảnh, đồng bộ CUDA, trên GPU laptop. Số ms tuyệt đối chỉ có nghĩa trong phiên đo; chỉ dùng tỉ lệ (khoảng 3,5 lần ở suy luận, 2,9 lần cả tiền và hậu xử lý).

**Có thể nói mô hình tổng quát hóa sang loài hoặc miền khác không?** Không. Chỉ có một bộ ngoài (Hydrochoerus hydrochaeris), mọi ảnh đều có capybara. Chưa đo báo động giả trên cảnh vắng capybara, video, loài khác hay camera khác.

**Vì sao không so với zero-shot (Grounding DINO, OWL-ViT)?** Ngoài phạm vi của đề (hai mô hình, một lớp, ảnh tĩnh); chỉ nhắc đến trong tổng quan. Không khẳng định hơn hay kém zero-shot.

**Phần nào của ai?** NHH: lý thuyết, thiết kế đánh giá, phân tích, tài liệu. BDGB: dữ liệu, huấn luyện và chạy hai mô hình, demo. NHH không chạy thực nghiệm; mọi số liệu do BDGB cung cấp và NHH đã đối chiếu (tự cộng lại TP/FN, tính lại P/R, khớp file lỗi với `metrics.csv`).

## 3. Trước khi trình bày

- [Cài đặt, chạy demo và bàn giao checkpoint](../../demo/README.md).
- [Quy trình huấn luyện và đánh giá](../../experiment/README.md), [kết quả lượt 2](../../experiment/repeat/RESULTS.md) và [SHA-256 của checkpoint](../../experiment/repeat/metrics.csv).
- Kiểm tra nguồn điện, bộ cài và lưới ảnh 632 lưu sẵn. Lượt 2 ghi nhận nguồn AC ở 188/188 mẫu khi train, nhiệt độ GPU tối đa 90 °C.
