# Dataset và độ đo

Xem [thống kê dữ liệu](../data/DATASET_SUMMARY.md), [giao thức seed 42](../data/protocol/manifest.json) và [kết quả lượt 2](06_ket_qua_va_phan_tich.md). Phiên bản thư viện dùng cho thực nghiệm là Ultralytics 8.4.226.

## 1. Mô tả dataset (tiêu chí 4.1)

### 1.1 Nguồn và giấy phép

| Bộ | Nguồn | Giấy phép | Vai trò |
|---|---|---|---|
| FCU Capybara v1 | Roboflow Universe (`fcu-4rtty/capybara-laaqx`, bản 1) | CC BY 4.0 | Huấn luyện, validation, kiểm thử nội bộ |
| Hydrochoerus hydrochaeris v1 | Roboflow Universe (`jardim-botnico-ufjf-rcgb8`, bản 1) | CC BY 4.0 | Đánh giá ngoài (không dùng để huấn luyện) |

Bản xuất ban đầu của bộ chính có 4.525 ảnh JPEG, 8.920 khung bao, định dạng YOLO; ảnh đã được kéo giãn về 256 × 256 và tăng cường độ phơi sáng (theo ghi chú xuất của Roboflow). Bộ ngoài có 912 ảnh, 1.061 khung bao, một lớp `capivara`, không tăng cường.

### 1.2 Các bước chuẩn bị (do BDGB thực hiện)

1. **Gộp lớp.** Bản xuất gốc có 7.884 khung lớp `capybara` và 1.036 khung lớp `15`. Sau khi kiểm tra 30 ảnh mẫu có lớp `15`, nhóm gộp hai lớp thành `capybara` (mã 0). Nhóm chưa xác minh độc lập toàn bộ 1.036 khung.
2. **Khử trùng lặp.** Phát hiện 145 cặp ảnh giống hệt từng byte trong tập huấn luyện; 132 ảnh trong tập validation và 40 ảnh kiểm thử nghi là biến thể của ảnh huấn luyện (cùng tên gốc, khác hậu tố Roboflow).
3. **Chia lại theo nhóm** (30/11, seed 42): gộp ảnh cùng tên gốc, đưa toàn bộ ảnh từ một trạm bẫy ảnh đã nhận diện vào huấn luyện, rà thêm bằng tương quan ảnh xám thu nhỏ (có xét ảnh lật ngang, ngưỡng 0,95). Ở cả tập validation và tập kiểm thử, nhóm chỉ giữ một ảnh cho mỗi tên gốc.

### 1.3 Thống kê các tập dùng cho thực nghiệm

| Tập | Số ảnh | Số khung bao | Tên ảnh gốc | Nhóm | Ảnh từ trạm bẫy ảnh |
|---|---:|---:|---:|---:|---:|
| Huấn luyện 100% | 3.111 | 6.140 | 627 | 349 | 470 |
| Huấn luyện 50% | 1.556 | 3.129 | 318 | 207 | 470 |
| Huấn luyện 25% | 778 | 1.405 | 170 | 151 | 0 |
| Validation | 134 | 256 | 134 | 127 | 0 |
| Kiểm thử | 134 | 265 | 134 | 122 | 0 |
| Ngoài (Hydrochoerus) | 912 | 1.061 | — | — | — |

Ba tập không trùng ảnh, tên ảnh gốc hoặc mã nhóm. Ba mức train lồng nhau 25% ⊂ 50% ⊂ 100%. Không có ảnh mang tên theo quy ước của trạm đã nhận diện trong validation và test.

Bộ ngoài gồm 797 ảnh có một khung và 115 ảnh có từ hai đến bốn khung. Trung vị diện tích khung là 19,9% diện tích ảnh, so với 15,4% trên FCU test và 11,0% trên FCU train 100%. Kích thước phổ biến nhất là 500 × 375 pixel.

### 1.4 Hạn chế của dữ liệu

- **Ảnh không chứa capybara (negative images).** Tập kiểm thử và tập ngoài đều thiếu loại ảnh này. Một ảnh trong tập validation có nhãn rỗng, nhưng nhóm chưa xác minh ảnh đó có capybara hay không.
- **Nhãn chưa được gán lại độc lập.** Nhãn lấy từ Roboflow, nhóm không có tập kiểm thử tự gán nhãn; chất lượng nhãn là giới hạn của kết quả.
- **Quy mô đánh giá.** Tập validation và tập kiểm thử chỉ có 134 ảnh mỗi tập. Chênh lệch vài điểm phần trăm chưa chắc có ý nghĩa thống kê.
- **Thành phần cảnh thay đổi theo mức dữ liệu:** 470 ảnh trạm bẫy ảnh chỉ xuất hiện từ mức 50%, nên so 25% với 50% không chỉ khác về số lượng.
- **Rò rỉ còn sót:** do thiếu mã trạm và mã phiên chụp, một số khung hình cùng phiên nhưng khác nhau nhiều vẫn có thể nằm ở các tập khác nhau.
- **Ảnh 256 × 256 kéo giãn** làm méo tỉ lệ; ảnh ngoài có độ phân giải khác (đa số 500 × 375), nên chênh lệch giữa tập kiểm thử và tập ngoài còn gồm cả khác biệt xử lý ảnh.

### 1.5 Quy tắc kiểm tra nhãn đã áp dụng

| Quy tắc | Cách kiểm tra |
|---|---|
| Mỗi ảnh có đúng một tệp nhãn; định dạng YOLO hợp lệ | Quét tự động: không có dòng sai định dạng, khung vượt biên, khung trùng |
| Khung bao đủ lớn | Có 12 khung huấn luyện nhỏ hơn 4 px (lần kiểm tra 28/11); khung nhỏ hơn 1/64 diện tích ảnh chiếm 7,9% ở huấn luyện chính |
| Một lớp duy nhất | Gộp lớp `15` vào `capybara` (xem 1.2) |
| Không rò rỉ giữa các tập | Mã băm SHA-256, tên ảnh gốc, tương quan ảnh thu nhỏ, kiểm tra bằng mắt |
| Ảnh âm | Hiện gần như không có (xem 1.4) |

*Chưa có quy tắc chính thức cho* vật bị che hoặc bị cắt, đàn dính nhau và các đối tượng dễ nhầm (tượng, tranh, thú bông, nutria, lợn): tài liệu của tập dữ liệu không nêu. Mục 1.6 ghi lại thói quen gán nhãn **quan sát được**; đó là mô tả, không phải quy tắc do nhóm đặt.

### 1.6 Thói quen gán nhãn quan sát được, kích thước khung và điều kiện ảnh

Số liệu tính trực tiếp từ tệp nhãn YOLO của ba tập (seed 42). Phần mô tả thói quen gán nhãn dựa trên xem bằng mắt một số ít ảnh (khoảng 20 ảnh khó, trong đó có hai ảnh ở Hình 2 của `docs/01`), nên chỉ là quan sát, chưa đo có hệ thống.

**Thói quen gán nhãn (quan sát bằng mắt)**

- Mỗi cá thể nhìn thấy được có một khung riêng, kể cả con non.
- Khung con non thường nằm lọt trong khung con trưởng thành đứng cạnh hoặc che trước nó.
- Với cá thể bị che một phần, khung có xu hướng bao cả phần bị che (khung "đầy đủ" thay vì chỉ phần nhìn thấy), nên các khung chồng lên nhau nhiều ở đàn dày đặc.
- Chưa thấy trường hợp gán nhãn cho tượng, tranh hay thú bông trong các ảnh đã xem; chưa quét có hệ thống.

**Số liệu khung và ảnh** (diện tích khung chia cho diện tích ảnh)

| Chỉ số | Huấn luyện | Validation | Kiểm thử |
|---|---:|---:|---:|
| Ảnh / khung | 3.111 / 6.140 | 134 / 256 | 134 / 265 |
| Khung mỗi ảnh: trung bình / trung vị / tối đa | 1,97 / 2 / 13 | 1,91 / 1 / 12 | 1,98 / 1 / 9 |
| Ảnh có ít nhất 2 khung | 56,7% | 38,1% | 44,0% |
| Ảnh có ít nhất 4 khung | 7,4% | 13,4% | 13,4% |
| Diện tích khung: trung vị | 0,110 | 0,128 | 0,154 |
| Diện tích khung: phân vị 10% – 90% | 0,023 – 0,428 | 0,012 – 0,553 | 0,029 – 0,540 |
| Khung nhỏ hơn 2% diện tích ảnh | 8,8% | 17,6% | 7,5% |
| Khung nhỏ hơn 5% diện tích ảnh | 25,6% | 30,9% | 20,0% |
| Ảnh có khung chạm mép (trong 0,5% bề rộng/cao) | 9,4% | 2,2% | 6,7% |
| Ảnh có hai khung IoU > 0,3 | 3,2% | 5,2% | 4,5% |
| Ảnh có khung bị khung khác che hơn 50% diện tích (giao / diện tích khung nhỏ) | 9,5% | 9,7% | 17,2% |
| Ảnh không có khung | 0 | 1 | 0 |

Nhận xét, chỉ trong phạm vi bảng:

- Khung kiểm thử lớn hơn khung huấn luyện (trung vị 0,154 so với 0,110), và tỉ lệ ảnh có khung lồng nhau nhiều ở kiểm thử cao hơn (17,2% so với 9,5%). Phân bố hai tập không giống nhau; với 134 ảnh, chênh lệch này có thể chỉ là dao động mẫu, chưa kiểm định.
- Tỉ lệ bounding box nhỏ (dưới 2% diện tích ảnh) trên tập validation là 17,6%, cao hơn gấp đôi mức 7,5% trên tập kiểm thử.
- Tập huấn luyện gồm 627 ảnh gốc, trung bình khoảng 5 ảnh mỗi ảnh gốc (nhiều ảnh có số liệu khung giống hệt nhau, phù hợp với phép tăng cường của Roboflow), nên thống kê huấn luyện bị lặp theo ảnh gốc; tập validation và tập kiểm thử có 134 ảnh gốc khác nhau trong mỗi tập.
- Ảnh 258 có bốn cá thể. Việc đối chiếu hình và nhãn chưa cho thấy bằng chứng ảnh bị lật sai.

**Điều kiện ảnh.** Toàn bộ ảnh 256 × 256 đã kéo giãn (xem 1.4). Có ảnh xám và ảnh màu; chưa đếm tỉ lệ ngày/đêm, nước/cỏ, nên chưa có số liệu theo điều kiện ảnh. Phân tích lỗi theo điều kiện (mục 2.5) mới ở mức xem mẫu.

**Phiên bản nhãn.** Nhóm giữ đủ 134 ảnh và dùng nhãn trước hiệu đính cho kết quả chính. [Đối chiếu hai phiên bản ảnh 16](../experiment/repeat/label16_comparison.csv) chỉ thay một khung. Chưa có tập được gán nhãn lại độc lập.

## 2. Độ đo (tiêu chí 4.2)

### 2.1 Định nghĩa

Dự đoán gồm (box, confidence). Dự đoán được tính là **đúng (TP)** nếu IoU với một bounding box chuẩn chưa được ghép đạt ngưỡng $\tau$:

$$
\mathrm{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

Mỗi bounding box chuẩn chỉ ghép tối đa một dự đoán (ưu tiên confidence cao hơn). Dự đoán không ghép được là **FP**; bounding box chuẩn không có dự đoán ghép là **FN**.

$$
\mathrm{Precision} = \frac{TP}{TP + FP}, \qquad \mathrm{Recall} = \frac{TP}{TP + FN}
$$

**AP** là diện tích dưới đường Precision–Recall khi quét ngưỡng confidence, tính ở $\tau$ cố định. Ultralytics 8.4.226 dùng nội suy 101 điểm recall kiểu COCO (`compute_ap`, `utils/metrics.py:809-813`):

$$
\mathrm{AP}_\tau = \frac{1}{101}\sum_{r \in \{0,\,0.01,\,\ldots,\,1\}} p_{\mathrm{interp}}(r), \qquad p_{\mathrm{interp}}(r) = \max_{r' \ge r} p(r')
$$

Với một lớp, mAP bằng AP của lớp đó:

$$
\mathrm{mAP@0.5} = \mathrm{AP}_{0.5}, \qquad \mathrm{mAP@0.5{:}0.95} = \frac{1}{10}\sum_{\tau \in \{0.50,\,0.55,\,\ldots,\,0.95\}} \mathrm{AP}_\tau
$$

mAP@0.5 đo khả năng tìm đúng đối tượng ở mức khớp lỏng; mAP@0.5:0.95 phạt thêm sai số vị trí khung.

### 2.2 Cách tính Precision và Recall

Các phép đo ban đầu tại [kết quả lượt gốc](../experiment/RESULTS.md) dùng điểm F1 do thư viện chọn trên từng tập đánh giá. Báo cáo dùng quy trình dưới đây.

Với mỗi checkpoint, nhóm chọn ngưỡng confidence tối đa hóa F1 trên 134 ảnh của tập validation. Khi hòa, nhóm chọn ngưỡng cao nhất. Nhóm giữ nguyên ngưỡng cho FCU test và bộ ngoài, ghép một–một theo confidence giảm dần tại IoU ≥ 0,5. mAP lấy từ `val()` với ngưỡng confidence ban đầu 0,001, độc lập với ngưỡng vận hành.

[Mã đánh giá lượt 2](../experiment/pipeline/evaluate_corrected.py) dùng `conf=0.001`, `imgsz=256`, batch 1 và NMS IoU 0,70 cho YOLOv8s. Với ảnh FCU, YOLOv8s dùng tensor 256 × 256 khi gọi `predict()` và 288 × 288 khi gọi `val()`. RT-DETR-L dùng 256 × 256 cho cả hai. Xem báo cáo §4.1.

### 2.3 Đo tốc độ

Ultralytics ghi riêng tiền xử lý, suy luận và hậu xử lý. Cột `wall` đo từ đầu đến cuối lệnh `predict()` sau đồng bộ CUDA, bao gồm cả chi phí gọi hàm. Dữ liệu đã nạp sẵn vào RAM.

Phép đo lượt 2 dùng 40 ảnh đọc sẵn, 12 ảnh cho inference warmup, 5 lượt xoay thứ tự cấu hình, batch 1, FP32 và `imgsz=256`. Mỗi checkpoint có 200 quan sát.

Gộp ba mức cho mỗi mô hình, trung vị suy luận là 6,0 và 20,8 ms/ảnh. Toàn bộ lệnh predict mất 7,6 và 21,8 ms/ảnh. Các tỉ số chỉ phản ánh phiên đo này trên RTX 5050 Laptop.

Các số [đối chứng lượt đầu](../experiment/recheck/RESULTS.md) được lưu riêng. Không ghép số đo từ các phiên khác nhau để so sánh tốc độ.

### 2.4 Khảo sát 25% / 50% / 100% dữ liệu huấn luyện

- Ba mức lồng nhau 25% ⊂ 50% ⊂ 100% (778 / 1.556 / 3.111 ảnh), lấy mẫu theo nhóm, seed 42. Nhóm giữ nguyên tập validation và tập kiểm thử.
- Cố định 10 epoch, ảnh 256, batch 8, AdamW 1e-4 và seed 42. Hai mô hình khác cách xử lý ảnh và tốc độ học của bias khi bắt đầu warmup.
- Các biến thể phơi sáng có sẵn trong FCU khác với tăng cường trực tuyến khi train. Cả sáu cấu hình lượt 2 bật Mosaic suốt 10 epoch, lật ngang, thay đổi tỉ lệ, tịnh tiến và biến đổi HSV. [Cấu hình và lịch sử validation](06_ket_qua_va_phan_tich.md) nêu chi tiết.
- Ba mức dữ liệu tương ứng 980, 1.950 và 3.890 batch trong 10 epoch. Số bước tối ưu cũng tăng, nên phép so sánh chưa kiểm soát chi phí tính toán.
- Nhóm chọn checkpoint theo fitness của Ultralytics (mAP50–95 trên tập validation) và không dùng tập kiểm thử để điều chỉnh mô hình.
- Hai lượt cùng seed 42 với `deterministic=false` cho thấy mức dao động quan sát được, chưa đủ để suy ra ngưỡng ý nghĩa thống kê.
- Ở mức 25% và 50%, hạ `warmup_bias_lr` từ 0,1 xuống 0,0001 làm mAP50–95 validation của RT-DETR-L trong [đối chứng](../experiment/recheck/RESULTS.md) tăng từ 0,035 và 0,047 lên 0,469 và 0,484. YOLOv8s giữ 0,1 và chưa có đối chứng tương ứng.

### 2.5 Phân loại lỗi trong báo cáo §4.6

| Loại | Định nghĩa tại ngưỡng chọn trên validation và IoU ghép 0,5 |
|---|---|
| Bỏ sót (FN) | Bounding box chuẩn không có dự đoán ghép |
| Báo thừa (FP) | Dự đoán không ghép được với bounding box chuẩn nào |
| Định vị sai | Có dự đoán trùm lên đối tượng nhưng IoU dưới ngưỡng |
| Nhóm điều kiện ảnh | Đàn đông, bị che, đối tượng nhỏ, ảnh hồng ngoại, ảnh trạm bẫy |

Các ảnh xếp hạng trong [lượt 2](../experiment/repeat/RESULTS.md) dùng confidence 0,25. [Phân tích từng khung](../experiment/repeat/review/README.md) và ứng dụng dùng ngưỡng riêng tối đa hóa F1 trên validation.

### 2.6 Kết quả chi tiết

Xem [các bảng và phân tích](06_ket_qua_va_phan_tich.md) và [số liệu gốc](../experiment/repeat/metrics.csv).
