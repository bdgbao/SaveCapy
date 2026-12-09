# Checklist NHH — Capybara Detection

**Hạn nộp: 18/12/2026.** NHH phụ trách lý thuyết, thiết kế đánh giá, phân tích và tài liệu; không chạy thực nghiệm.

Nguồn: `Task.md` (phân công, deadline), brainstorm (nội dung), bảng tiêu chí 100 điểm (`[n đ]`).
Phạm vi theo `Task.md`: YOLOv8s và RT-DETR-L, **không** có baseline zero-shot (khác brainstorm).
Đầu việc con và mốc "nên xong sớm" là đề xuất.

## Tiến độ (cập nhật 10/12, 00:10)
Quy tắc: xong đầu việc nào thì cập nhật file này ngay.

| Mục | Xong | Còn lại | File |
|---|---|---|---|
| §1 Đề tài, bài toán | 6/6 | Xong | `docs/01_dong_co_bai_toan.md` |
| §2 Phương pháp | 7/7 | Xong (T001 ACCEPTED) | `docs/03_phuong_phap.md` |
| §3 Dataset, độ đo | 12/14 | Đối tượng dễ nhầm (tượng, tranh, nutria, lợn) chưa quét; ảnh âm/dedup (nhóm ảnh gốc không trùng giữa train/valid/test: đã kiểm id; chưa có ảnh âm). Tập test sạch: giữ đủ 134 ảnh (nhãn ảnh 16 đã sửa sau lượt 2, bảng dùng nhãn cũ) | `docs/05_dataset_va_do_do.md` |
| §4 Kết quả, kết luận | 1/5 (nháp 4 mục) | Demo: BDGB đã có mã và README (`6281d38`), còn bàn giao checkpoint, mô tả cài đặt và ảnh chụp màn hình (BDGB điền). Đã có: lượt 2 chính thức, danh sách lỗi theo box, quyết định giữ test 134 ảnh, phân tích đã vào `docs/06` §5 | `docs/06_ket_qua_va_phan_tich.md` |

## Điểm theo trách nhiệm
| Tiêu chí | Điểm | NHH | Mục |
|---|---|---|---|
| 1. Lý do, cơ sở | 5 | Chính | §1 |
| 2.1 Phát biểu bài toán | 15 | Chính | §1 |
| 2.2 Hình minh họa | 5 | Chính | §1 |
| 3. Phương pháp | 30 | Chính | §2 |
| 4.1 Mô tả dataset | 10 | Viết, BDGB cấp số liệu | §3 |
| 4.2 Độ đo | 10 | Chính | §3 |
| 4.3 Kết quả | 5 | Trình bày, BDGB chạy | §4 |
| 4.4 Demo, thực nghiệm khác tài liệu | 5 | Trình bày, BDGB làm | §4 |
| 5. Nhận xét, kết luận | 5 | Chính | §4 |
| 6. Slide | 5 | Chính | §5 |
| 7. Hỏi đáp | 5 | Cùng BDGB | §6 |

NHH viết chính các mục tổng 85 điểm; ưu tiên mục 3, 2.1 và 4.1–4.2 (65 điểm).

## 1. Đề tài và bài toán — hạn 28/11 [25 đ]
- [x] [5 đ] Chọn **một** lý do chính (gợi ý: lọc/đếm ảnh camera bẫy); cảnh báo va chạm giao thông, xung đột người–động vật, nghiên cứu khoa học là phụ
- [x] Tìm nguồn cho từng cơ sở thực tế (xe cán, ve và bệnh sốt đốm Brazil...); bỏ ý không có nguồn
- [x] [15 đ] Input: ảnh tĩnh RGB. Output: danh sách (box, lớp capybara, confidence), có thể rỗng
- [x] Định nghĩa dự đoán đúng (ngưỡng IoU), ràng buộc và thách thức: che khuất, đàn đông, con non, loài dễ nhầm, domain shift
- [x] Phạm vi: một lớp, ảnh tĩnh; không video, tracking, thiết bị biên, đa loài, zero-shot
- [x] [5 đ] Hình input → output, có ảnh khó (đàn, che khuất); ghi nguồn và license — *`docs/figures/input_output_real.png` (FCU Capybara v1, CC BY 4.0; bản quyền ảnh gốc chưa kiểm chứng, đã ghi trong chú thích)*

**Xong khi:** người ngoài nhóm đọc là nói được input, output, giới hạn và lý do.

## 2. Phương pháp — hạn 02/12 [30 đ]
- [x] Tổng quan: one-stage (YOLO), two-stage (Faster R-CNN), transformer (DETR/RT-DETR), open-vocabulary (Grounding DINO, OWL-ViT) chỉ nhắc đến
- [x] Vì sao chọn YOLOv8s và RT-DETR-L
- [x] YOLOv8: sơ đồ pipeline, backbone–neck–head, anchor-free, gán nhãn, loss, NMS
- [x] RT-DETR: sơ đồ pipeline, backbone, hybrid encoder, chọn query, decoder, bipartite matching, loss
- [x] **Bảng khác biệt** (tiêu chí yêu cầu làm nổi bật): kiến trúc, matching, loss, NMS, chi phí; so với cả phương pháp khác
- [x] Trích dẫn paper RT-DETR, tài liệu Ultralytics và paper các phương pháp được nhắc
- [x] Đối chiếu công thức loss với nguồn, đúng phiên bản BDGB dùng — *Ultralytics 8.4.226 (T001, `reports/T001-report.md`); đã sửa `docs/03` mục TAL (topk=10, nới box <16 px) và NMS IoU (val 0,7, predict 0,5); α, γ "theo paper" chưa đối chiếu paper*

**Xong khi:** giải thích được mỗi sơ đồ không cần đọc chữ; mỗi khẳng định có nguồn.

## 3. Dataset và độ đo — hạn 04/12 [20 đ]
### Quy tắc kiểm tra nhãn (nên gửi BDGB trước 30/11)
- [x] Cách vẽ box; vật bị che, bị cắt, quá nhỏ, đàn dính nhau — *`docs/05` §1.6: thói quen quan sát bằng mắt (khoảng 20 ảnh), chưa phải quy tắc chính thức*
- [ ] Trường hợp mơ hồ: tượng, tranh, thú bông, nutria, lợn
- [ ] Ảnh âm; dedup, không để ảnh gần trùng giữa các split
- [x] **Chốt với BDGB: có tự gán nhãn tập test sạch (100–200 ảnh) không, ai gán** — *quyết định 09/12: giữ đủ tập test 134 ảnh, không lọc ảnh khó (ảnh khó là phần khó thật của test); riêng nhãn ảnh 16 được mở rộng sau lượt 2, bảng dùng nhãn cũ, ảnh hưởng tối đa 1 khung/265; nêu hạn chế chất lượng nhãn; `experiment/repeat/review/README.md`*

### [10 đ] Mô tả dataset (thống kê BDGB, 03/12)
- [x] Dựng sẵn mẫu bảng gửi BDGB — *BDGB đã cấp số liệu; thống kê ở `docs/05` §1.3*
- [x] Nguồn thực dùng (ứng viên: Roboflow Universe, Open Images, iNaturalist), license — *FCU Capybara v1 và Hydrochoerus hydrochaeris v1, đều CC BY 4.0*
- [x] Số ảnh, số box, kích thước box, split, điều kiện ảnh, ảnh mẫu — *`docs/05` §1.3, §1.6; ảnh mẫu: `docs/01` Hình 2; chưa có thống kê ngày/đêm, nước/cỏ*
- [x] Các bước gộp, dedup, kiểm tra nhãn — *`docs/05` §1.2, §1.5; che khuất: §1.6; chưa kiểm đối tượng dễ nhầm*

### [10 đ] Độ đo (nên chốt trước khi BDGB train)
- [x] IoU, Precision, Recall, mAP@0.5, mAP@0.5:0.95: công thức và ý nghĩa — *`docs/05` §2.1–2.2*
- [x] Ngưỡng confidence chọn trên validation — *BDGB đã tính lại (c3ef26e); `docs/05` §2.2*
- [x] Tốc độ: cùng phần cứng, image size, batch, precision; nêu có tính pre/post-processing và NMS — *cách đo ở `docs/05` §2.3; số tốc độ chỉ có nghĩa tương đối (GPU laptop)*
- [x] 25/50/100% dữ liệu train: tập con lồng nhau, cố định seed, giữ nguyên validation/test — *`docs/05` §2.4, khớp `data/protocol`*
- [x] Loại lỗi FP/FN và nhóm điều kiện ảnh để phân tích — *`docs/05` §2.5*
- [x] Mẫu bảng kết quả để BDGB điền — *`docs/05` §2.6*

**Xong khi:** BDGB chạy được mà không phải tự quyết định thêm.

## 4. Kết quả và kết luận — hạn 13/12 [15 đ]
Nhận từ BDGB (11/12): bảng số liệu, biểu đồ, ảnh đúng/sai, cấu hình.
- [x] Kiểm tra cùng split, cùng quy trình; test không dùng để chỉnh mô hình — *đã kiểm tra; ghi chú: chỉ RT-DETR-L hạ `warmup_bias_lr`, YOLOv8s chưa đối chứng*
- [ ] [5 đ] Bảng kết quả hai mô hình, so sánh chất lượng–chi phí — *bản nháp theo lượt 2: `docs/06` §2–4*
- [ ] [5 đ] Trình bày thí nghiệm 25/50/100% như phần thực nghiệm riêng của nhóm; chừa chỗ cho demo (14/12)
- [ ] [5 đ] Phân tích FP/FN theo loại, kèm ảnh; nhận xét, hạn chế, kết luận, hướng phát triển (video, đếm đàn, đa loài, ONNX, SAM) — *nháp: `docs/06` §5–7; phân tích theo box lượt 2 cho cả hai mô hình (`capybara_box_errors.csv`), ảnh 16/632/258 đã xem; còn chờ BDGB rà 15 ảnh sai ở mọi cấu hình trước khi coi là xong*
- [ ] Chỉ kết luận trong phạm vi đã đo; không nói đã vượt zero-shot hay tổng quát hóa cross-dataset nếu không có thí nghiệm

**Xong khi:** mỗi nhận xét chỉ được về một bảng, biểu đồ hoặc ảnh.

## 5. Báo cáo và slide — hạn 15/12 [5 đ cho slide]
- [x] Dựng khung slide theo thứ tự tiêu chí 1 → 5 — *`slides/slides.tex` (27 trang Beamer) và `report/report.tex` (17 trang); còn chờ mục Demo của BDGB*
- [ ] Nhận mô tả cài đặt, cấu hình, README demo từ BDGB (14/12) — *README và mã demo đã có (`6281d38`); BDGB điền mục Demo và bàn giao checkpoint*
- [ ] Slide đầy đủ, dễ hiểu, **có số trang** — *đã có số trang (27 trang); còn thiếu slide demo (chờ BDGB); báo cáo LaTeX 17 trang: `report/report.tex`, chờ mục Demo*
- [x] Trích dẫn, chú thích hình và bảng — *đã rà 10/12: không còn tham chiếu lỗi; 16 tài liệu đều được trích; báo cáo có 4 hình (thêm 2 sơ đồ pipeline) và 12 bảng đều có chú thích*
- [x] Tự chấm theo bảng tiêu chí — *`docs/07_tu_cham_va_hoi_dap.md` §1; chỗ yếu chính: mục Demo chờ BDGB*
- [ ] Gửi BDGB kiểm tra số liệu và mô tả cài đặt (BDGB hạn 16/12)

## 6. Rà soát, hỏi đáp — hạn 17/12 [5 đ, cùng BDGB]
- [ ] Sửa theo góp ý, rà soát chéo
- [ ] Chạy thử demo
- [x] Soạn câu hỏi: vì sao hai mô hình này, NMS vs matching, ý nghĩa mAP, chống rò rỉ dữ liệu — *`docs/07` §2 (13 câu); còn luyện cùng BDGB*
- [ ] Nắm phần của BDGB (cài đặt, cấu hình, demo) — *danh sách cần đọc: `docs/07` §3*

## 7. Nộp bài — hạn 18/12 (cùng BDGB)
- [ ] Chốt phiên bản
- [ ] Đủ báo cáo, slide, mã nguồn, README, demo
- [ ] Nộp và mở thử file đã nộp
