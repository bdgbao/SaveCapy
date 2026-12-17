> Ghi chú lịch sử trước khi hoàn thiện báo cáo. Xem [phiên bản hiện tại](../README.md) để lấy kết quả và hướng dẫn demo.

# Tự chấm theo bảng tiêu chí và chuẩn bị hỏi đáp (bản nháp, §6)

**Cập nhật 09/12.** Điểm bên dưới là **tự đánh giá của NHH**, không phải điểm chấm; dùng để biết chỗ còn yếu. Số liệu lấy từ `docs/06` (lượt 2) và `reports/report/report.tex` (17 trang), `reports/slides/slides.tex` (27 trang).

## 1. Tự chấm

| Tiêu chí | Điểm | Bằng chứng | Chỗ còn yếu | Mức tự đánh giá |
|---|---:|---|---|---|
| 1. Lý do, cơ sở | 5 | Báo cáo §1.1; cơ sở có nguồn (ve và bệnh sốt đốm Brazil, xe cán) | Bản quyền ảnh gốc của dataset chưa xác minh (đã ghi chú) | Tốt |
| 2.1 Phát biểu bài toán | 15 | §1.2–1.3: input ảnh RGB, output danh sách (khung, lớp, confidence), IoU ≥ 0,5, ràng buộc, thách thức, phạm vi | Không có | Tốt |
| 2.2 Hình minh họa | 5 | Hình 1 (hai ảnh thật có nhãn, ghi nguồn và giấy phép) | Ảnh chỉ có nhãn thật, không có dự đoán | Tốt |
| 3. Phương pháp | 30 | §2: pipeline và kiến trúc cả hai mô hình (Hình 2, 3), gán nhãn, loss, NMS, bảng khác biệt, đối chiếu mã Ultralytics 8.4.226 | Chỉ nhắc ngắn Faster R-CNN, Grounding DINO, OWL-ViT; không có sơ đồ kiến trúc chi tiết từng khối | Tốt, có thể thêm chi tiết |
| 4.1 Mô tả dataset | 10 | §3: nguồn, giấy phép, số ảnh, số khung, kích thước khung, thói quen gán nhãn | Chưa thống kê ngày/đêm, nước/cỏ; chưa quét đối tượng dễ nhầm; không có ảnh âm | Khá |
| 4.2 Độ đo | 10 | §3 (mục Độ đo): IoU, P, R, mAP, ngưỡng chọn trên validation, tốc độ, quy ước đo | Không có | Tốt |
| 4.3 Kết quả | 5 | §4: bảng test và bộ ngoài có khoảng tin cậy, hai lượt chạy, chi phí, phân tích lỗi theo box | Không phân biệt được hai mô hình trên test (trong vùng nhiễu); chỉ hai lượt, một seed | Tốt về trình bày, kết luận thận trọng |
| 4.4 Demo, thực nghiệm khác | 5 | Khảo sát 25/50/100% dữ liệu, hai lượt, bộ ngoài; mã demo và README (BDGB) | **Mục Demo trong báo cáo và slide còn trống** | Chưa đủ cho đến khi BDGB điền |
| 5. Nhận xét, kết luận | 5 | §5: hạn chế, kết luận trong phạm vi đã đo, hướng phát triển | Không có | Tốt |
| 6. Slide | 5 | 27 trang, có số trang, thứ tự theo tiêu chí, trích dẫn | Slide Demo là placeholder | Khá, chờ Demo |
| 7. Hỏi đáp | 5 | Mục 2 dưới đây | Cần luyện cùng BDGB | Chưa luyện |

**Việc để nâng điểm, theo thứ tự ưu tiên:** (1) BDGB điền Demo; (2) luyện hỏi đáp cùng BDGB; (3) nếu còn thời gian, thống kê điều kiện ảnh (nước/cỏ) và quét đối tượng dễ nhầm cho §4.1.

## 2. Câu hỏi dự kiến và ý trả lời

Mỗi ý trả lời đều phải bám số liệu trong `docs/06`; không nói ngoài phạm vi đã đo.

**Vì sao chọn YOLOv8s và RT-DETR-L?** Đại diện cho hai cách thiết kế khác nhau trong cùng nhóm thời gian thực: dự đoán dày đặc rồi lọc bằng NMS (YOLOv8s) và dự đoán tập hợp bằng query, ghép một-một, không NMS (RT-DETR-L). Cùng nhóm tốc độ nên so được chất lượng và chi phí.

**NMS khác ghép một-một (matching) thế nào?** YOLOv8s sinh nhiều khung chồng nhau; huấn luyện gán nhiều ứng viên dương cho một vật (Task-Aligned Assigner, top-k) và lúc suy luận dùng NMS (IoU 0,7 khi validate, 0,5 khi predict) để loại trùng. RT-DETR-L ghép một-một giữa query và vật thật bằng thuật toán Hungarian (chi phí lớp, L1, GIoU), nên mỗi vật tương ứng một query và không cần NMS. Hệ quả: YOLOv8s phụ thuộc ngưỡng NMS; RT-DETR-L không có bước đó nhưng nặng hơn.

**mAP, mAP@0.5 và mAP@0.5:0.95 nghĩa là gì?** AP là diện tích dưới đường Precision–Recall (nội suy 101 điểm kiểu COCO); mAP@0.5 coi đúng khi IoU ≥ 0,5; mAP@0.5:0.95 lấy trung bình từ 0,5 đến 0,95 nên phạt sai số vị trí. Một lớp nên mAP bằng AP của lớp đó. mAP không phụ thuộc ngưỡng confidence, còn P và R thì có.

**Chống rò rỉ dữ liệu thế nào?** Chia theo ảnh gốc: các biến thể tăng cường của cùng một ảnh gốc ở cùng một tập. Đã kiểm trên danh sách chia: 539 ảnh gốc ở train, 134 ở valid, 134 ở test, không có ảnh gốc nào xuất hiện ở hai tập. Ngưỡng confidence chọn trên validation và giữ nguyên cho test và bộ ngoài; test không dùng để chỉnh mô hình. Bộ ngoài Hydrochoerus là nguồn khác hẳn, không dùng khi huấn luyện.

**Vì sao RT-DETR-L không vượt trội dù là mô hình mới hơn?** Trên test, chênh lệch mAP nhỏ hơn khoảng 0,02, nằm trong dao động giữa hai lần chạy (mAP@0.5 lệch tới 0,019), nên không kết luận được ai hơn. Trên bộ ngoài RT-DETR-L cao hơn ở mAP@0.5:0.95 ở cả ba mức dữ liệu và cả hai lượt (gợi ý định vị khung tốt hơn). Cái giá: suy luận chậm khoảng 3 lần, huấn luyện khoảng 5,6 lần, tham số lớn khoảng 3 lần.

**Lượng dữ liệu ảnh hưởng thế nào?** Từ 25% lên 100%, mAP@0.5:0.95 trên test tăng khoảng 0,045 (YOLOv8s) và 0,040 (RT-DETR-L). Cần thận trọng: mức 50% và 100% có thêm 470 ảnh trạm bẫy ảnh mà 25% không có, trong khi test không có loại ảnh này.

**Hai mô hình sai ở đâu?** Bỏ sót chủ yếu khung nhỏ (dưới 2% diện tích ảnh: YOLOv8s sót 19/20, RT-DETR-L 13/20 ở 100%) và ảnh đông (từ 4 con trở lên: 41/88 và 25/88). Kích thước và mật độ chồng nhau nên chưa tách được. RT-DETR-L ít FN hơn ở cả ba mức; FN của YOLOv8s chủ yếu là không có dự đoán gần, của RT-DETR-L chủ yếu là lệch vị trí.

**Vì sao không bỏ ảnh khó khỏi test? Nhãn có bị sửa không?** Ảnh khó là phần khó thật của bài toán; loại chúng làm đổi độ khó của phép đo, nên giữ đủ 134 ảnh. Có một nhãn được sửa: ảnh 16 mở rộng sang phần thân sau, sau lượt 2 và sau khi đã thấy lỗi. Các bảng dùng nhãn trước sửa, chưa đánh giá lại; ảnh hưởng tối đa một khung trên 265, nhỏ hơn dao động giữa hai lượt chạy. Ca 632 (bóng phản chiếu) không sửa và được báo cáo như hạn chế mơ hồ phạm vi khung. Nếu cần bản hiệu đính phải rà độc lập toàn bộ 134 ảnh và báo cáo song song hai phiên bản.

**Cấu hình hai mô hình có công bằng không?** Cùng dữ liệu, 10 epoch, ảnh 256, batch 8, AdamW, lr0 1e-4, seed 42, FP32. Điểm không đối xứng: `warmup_bias_lr` của RT-DETR-L hạ xuống 1e-4 vì mặc định 0,1 làm huấn luyện sụp ở 25% và 50% dữ liệu; YOLOv8s giữ 0,1 và chưa có lượt đối chứng. Nêu rõ đây là hạn chế.

**Tốc độ đo thế nào, có tin được số ms không?** Cùng phiên, batch 1, 40 ảnh, 5 lượt xoay thứ tự, khởi động 12 ảnh, đồng bộ CUDA, trên GPU laptop. Số ms tuyệt đối chỉ có nghĩa trong phiên đo; chỉ dùng tỉ lệ (khoảng 3,5 lần ở suy luận, 2,9 lần cả tiền và hậu xử lý).

**Có thể nói mô hình tổng quát hóa sang loài hoặc miền khác không?** Không. Chỉ có một bộ ngoài (Hydrochoerus hydrochaeris), mọi ảnh đều có capybara, không có ảnh nền. Chưa đo báo động giả trên cảnh vắng capybara, video, loài khác hay camera khác.

**Vì sao không so với zero-shot (Grounding DINO, OWL-ViT)?** Ngoài phạm vi của đề (hai mô hình, một lớp, ảnh tĩnh); chỉ nhắc đến trong tổng quan. Không khẳng định hơn hay kém zero-shot.

**Phần nào của ai?** NHH: lý thuyết, thiết kế đánh giá, phân tích, tài liệu. BDGB: dữ liệu, huấn luyện và chạy hai mô hình, demo. NHH không chạy thực nghiệm; mọi số liệu do BDGB cung cấp và NHH đã đối chiếu (tự cộng lại TP/FN, tính lại P/R, khớp file lỗi với `metrics.csv`).

## 3. Phần của BDGB cần nắm (NHH đọc trước 17/12)

- Cài đặt demo, cách chạy, cách bàn giao checkpoint (`README.md`).
- Quy trình huấn luyện và đánh giá lượt 2 (`experiment/repeat/RESULTS.md`), SHA-256 của checkpoint trong `metrics.csv`.
- Cấu hình phần cứng và nhiệt: nguồn AC 188/188 lần lấy mẫu, GPU tối đa 90 °C (số do BDGB ghi, NHH chưa kiểm lại).
