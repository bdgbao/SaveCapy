# Dataset và độ đo

Nguồn số liệu: `data/DATASET_SUMMARY.md`, `data/protocol/` (nhánh `main` @ `dfadf0f`, tự kiểm tra lại từ các danh sách ảnh ngày 08/12) và `experiment/` (nhánh `experiments_and_results` @ `3594d53`, chưa merge). Kết quả và phân tích: xem `docs/06_ket_qua_va_phan_tich.md`. Mã đối chiếu: Ultralytics 8.4.226. Số liệu nào chưa được kiểm tra lại độc lập thì ghi rõ.

## 1. Mô tả dataset (tiêu chí 4.1)

### 1.1 Nguồn và giấy phép

| Bộ | Nguồn | Giấy phép | Vai trò |
|---|---|---|---|
| FCU Capybara v1 | Roboflow Universe (`fcu-4rtty/capybara-laaqx`, bản 1) | CC BY 4.0 | Huấn luyện, xác thực, kiểm thử nội bộ |
| Hydrochoerus hydrochaeris v1 | Roboflow Universe (`jardim-botnico-ufjf-rcgb8`, bản 1) | CC BY 4.0 | Đánh giá ngoài (không dùng để huấn luyện) |

Bản xuất ban đầu của bộ chính có 4.525 ảnh JPEG, 8.920 khung bao, định dạng YOLO; ảnh đã được kéo giãn về 256 × 256 và tăng cường độ phơi sáng (theo ghi chú xuất của Roboflow). Bộ ngoài có 912 ảnh, 1.061 khung bao, một lớp `capivara`, không tăng cường.

### 1.2 Các bước chuẩn bị (do BDGB thực hiện)

1. **Gộp lớp.** Bản xuất gốc có hai lớp: `capybara` (7.884 khung) và `15` (1.036 khung). BDGB xem 30 ảnh mang nhãn `15`, thấy là chuột lang nước, rồi gộp thành một lớp `capybara` (mã 0). *Hạn chế:* chỉ xem 30/1.036 khung (khoảng 3%), nên chưa chứng minh được toàn bộ khung lớp `15` là capybara.
2. **Khử trùng lặp.** Phát hiện 145 cặp ảnh giống hệt từng byte trong tập huấn luyện; 132 ảnh xác thực và 40 ảnh kiểm thử nghi là biến thể của ảnh huấn luyện (cùng tên gốc, khác hậu tố Roboflow).
3. **Chia lại theo nhóm** (30/11, hạt giống 42): gộp ảnh cùng tên gốc, đưa toàn bộ ảnh từ một trạm bẫy ảnh đã nhận diện vào huấn luyện, rà thêm bằng tương quan ảnh xám thu nhỏ (có xét ảnh lật ngang, ngưỡng 0,95). Xác thực và kiểm thử mỗi tập giữ một ảnh cho mỗi tên gốc.

### 1.3 Thống kê các tập dùng cho thực nghiệm

| Tập | Số ảnh | Số khung bao | Tên ảnh gốc | Nhóm | Ảnh từ trạm bẫy ảnh |
|---|---:|---:|---:|---:|---:|
| Huấn luyện 100% | 3.111 | 6.140 | 627 | 349 | 470 |
| Huấn luyện 50% | 1.556 | 3.129 | 318 | 207 | 470 |
| Huấn luyện 25% | 778 | 1.405 | 170 | 151 | 0 |
| Xác thực | 134 | 256 | 134 | 127 | 0 |
| Kiểm thử | 134 | 265 | 134 | 122 | 0 |
| Ngoài (Hydrochoerus) | 912 | 1.061 | — | — | — |

Đã tự kiểm tra từ danh sách ảnh: huấn luyện, xác thực và kiểm thử không có ảnh chung và không có tên ảnh gốc chung; 25% ⊂ 50% ⊂ 100%; không có ảnh mang tên kiểu trạm bẫy ảnh trong xác thực/kiểm thử. Chưa tự kiểm tra lại số khung bao và số nhóm (lấy từ `manifest.json` của BDGB).

Đặc điểm bộ ngoài (theo BDGB): 797 ảnh có một khung, 115 ảnh có nhiều khung (tối đa 4); khung trung vị chiếm 19,9% diện tích ảnh, so với 12,0% ở tập huấn luyện chính (kiểm tra 28/11); ảnh ban ngày và hồng ngoại từ bẫy ảnh; ảnh phổ biến nhất 500 × 375.

### 1.4 Hạn chế của dữ liệu (cần nêu trong báo cáo)

- **Không có ảnh nền** (không chứa capybara) ở xác thực, kiểm thử và bộ ngoài, nên không đo được báo động giả trên cảnh vắng capybara; mọi ảnh ngoài đều có ít nhất một capybara.
- **Nhãn chưa được gán lại độc lập.** Nhãn lấy từ Roboflow, nhóm không có tập kiểm thử tự gán nhãn; chất lượng nhãn là giới hạn của kết quả.
- **Xác thực và kiểm thử nhỏ** (134 ảnh mỗi tập): chênh lệch vài điểm phần trăm chưa chắc có ý nghĩa thống kê.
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

| Chỉ số | Huấn luyện | Xác thực | Kiểm thử |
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
- Số khung nhỏ trong xác thực (17,6% dưới 2% diện tích) gấp hơn hai lần kiểm thử (7,5%), nên hai tập không khó như nhau ở vật nhỏ.
- Tập huấn luyện gồm 627 ảnh gốc, trung bình khoảng 5 ảnh mỗi ảnh gốc (nhiều ảnh có số liệu khung giống hệt nhau, phù hợp với phép tăng cường của Roboflow), nên thống kê huấn luyện bị lặp theo ảnh gốc; xác thực và kiểm thử mỗi tập có 134 ảnh gốc khác nhau.
- Có 1 ảnh xác thực không có nhãn (không phải ảnh nền được chủ ý đưa vào). Ảnh kiểm thử số 258 trông như bản lật gương của một ảnh khác; chưa xác nhận, đã đề nghị BDGB kiểm tra.

**Điều kiện ảnh.** Toàn bộ ảnh 256 × 256 đã kéo giãn (xem 1.4). Có ảnh xám và ảnh màu; chưa đếm tỉ lệ ngày/đêm, nước/cỏ, nên chưa có số liệu theo điều kiện ảnh. Phân tích lỗi theo điều kiện (mục 2.5) mới ở mức xem mẫu.

**Còn chờ BDGB:** có tự gán nhãn lại tập kiểm thử sạch (100–200 ảnh) hay không. Nếu không, nêu nhãn Roboflow chưa được kiểm tra độc lập là hạn chế (đã có ở 1.4).

## 2. Độ đo (tiêu chí 4.2)

### 2.1 Định nghĩa

Dự đoán gồm (box, confidence). Dự đoán được tính là **đúng (TP)** nếu IoU với một box thật chưa được ghép đạt ngưỡng $\tau$:

$$
\mathrm{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

Mỗi box thật chỉ ghép tối đa một dự đoán (ưu tiên confidence cao hơn). Dự đoán không ghép được là **FP**; box thật không có dự đoán ghép là **FN**.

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

Ultralytics 8.4.226 báo Precision và Recall tại điểm F1 trung bình cao nhất sau khi làm trơn (`ap_per_class`, `utils/metrics.py:926-927`), điểm này được chọn **trên chính tập đang đánh giá**. Số liệu gốc của BDGB (`RESULTS.md`) dùng cách này, nên chưa theo đúng nguyên tắc chọn ngưỡng trên validation.

BDGB đã tính lại (commit `377d780`, `c3ef26e`): chọn ngưỡng confidence $c^*$ làm F1 cao nhất trên 134 ảnh validation (hòa thì lấy ngưỡng cao hơn), giữ nguyên $c^*$ cho test và bộ ngoài, ghép một–một theo confidence giảm dần ở IoU ≥ 0,5. **Báo cáo dùng các số lượt 2, bản chính thức** (`experiment/repeat/metrics.csv`; lượt 1: `experiment/recheck/fixed_pr.csv`, `experiment/RT-DETR/corrected/metrics.csv`, dùng để đo dao động). mAP không phụ thuộc ngưỡng nên không đổi.

Cấu hình đánh giá (`experiment/common.py`): confidence 0,001 (đủ điểm cho đường P–R), NMS IoU 0,7, kích thước 256, batch 1. Ngưỡng của hai kiến trúc có thang khác nhau, nên không so sánh trực tiếp giá trị ngưỡng.

### 2.3 Đo tốc độ

Ultralytics tách thời gian mỗi ảnh thành tiền xử lý, suy luận và hậu xử lý (NMS với YOLOv8; lọc top-k với RT-DETR). Báo **tổng ba thành phần** (wall) và ghi rõ có gồm hậu xử lý, vì NMS chỉ có ở YOLOv8.

Cách đo đã dùng (`experiment/recheck/`): 40 ảnh cách đều, đọc sẵn vào RAM, khởi động 12 ảnh, 5 lượt xoay thứ tự mô hình, batch 1, FP32, ảnh 256; mỗi phân vị gồm 200 quan sát. Kết quả: khoảng **8,7 ms (YOLOv8s)** và **27,5 ms (RT-DETR-L gốc)**, tức chậm khoảng 3 lần.

**Cập nhật 09/12 (lượt 2, `experiment/repeat/`):** cả hai mô hình được đo xoay thứ tự trong cùng một phiên (1.200 mẫu), cho tỉ lệ suy luận khoảng 3,5 lần và tổng khoảng 2,9 lần; xem `docs/06` mục 4. Phần dưới mô tả lượt 1.

**Giới hạn (lượt 1):** phép đo RT-DETR-L đã sửa ở phiên khác cho khoảng 128 ms cho cùng kiến trúc. Trong một phiên, độ dao động hẹp, nên chênh lệch nằm giữa các phiên; giải thích khả dĩ là GPU laptop không giữ trạng thái ổn định xuyên suốt (giả thuyết, chưa kiểm chứng). Quy tắc: chỉ so sánh số đo cùng phiên và xen kẽ, báo tỉ lệ thay vì số ms tuyệt đối.

### 2.4 Khảo sát 25% / 50% / 100% dữ liệu huấn luyện

- Ba mức lồng nhau 25% ⊂ 50% ⊂ 100% (778 / 1.556 / 3.111 ảnh), lấy mẫu theo nhóm, hạt giống 42; xác thực và kiểm thử giữ nguyên.
- Cùng cấu hình huấn luyện cho cả sáu lượt (10 epoch, ảnh 256, batch 8, AdamW 1e-4, hạt giống 42).
- Chọn checkpoint theo fitness của Ultralytics trên xác thực; kiểm thử không dùng để chỉnh mô hình.
- Một hạt giống và 10 epoch: chưa đo được độ biến thiên giữa các lần chạy.
- RT-DETR-L ở 25% và 50% ban đầu gần như không học được (mAP@0,5 trên test 0,056 và 0,085). BDGB xác định nguyên nhân là `warmup_bias_lr` mặc định 0,1; hạ về 1e-4 thì mAP@0,5:0,95 trên validation tăng từ khoảng 0,03–0,05 lên khoảng 0,47–0,48 (lượt đối chứng, một seed). RT-DETR-L đã huấn luyện lại ở cả ba mức với giá trị này (`experiment/RT-DETR/corrected/`). YOLOv8s giữ mặc định 0,1 và chưa đối chứng; cần ghi rõ trong báo cáo.

### 2.5 Phân loại lỗi để phân tích (mục 4.3 và 5)

| Loại | Định nghĩa (ngưỡng IoU ghép 0,5; confidence minh họa 0,25) |
|---|---|
| Bỏ sót (FN) | Box thật không có dự đoán ghép |
| Báo thừa (FP) | Dự đoán không ghép được với box thật nào |
| Định vị sai | Có dự đoán trùm lên đối tượng nhưng IoU dưới ngưỡng |
| Nhóm điều kiện ảnh | Đàn đông, bị che, đối tượng nhỏ, ảnh hồng ngoại, ảnh trạm bẫy |

Ảnh minh họa của YOLOv8s đã được BDGB sinh lại với NMS IoU 0,7 (khớp số liệu val/test). Ảnh của RT-DETR-L hiện còn sinh từ checkpoint cũ (`warmup_bias_lr` = 0,1), cần sinh lại từ `runs/corrected/` trước khi đưa vào báo cáo.

### 2.6 Mẫu bảng kết quả

| Mô hình | Train | Tập đánh giá | Precision | Recall | mAP50 | mAP50–95 | Tốc độ (ms/ảnh, trung vị) |
|---|---:|---|---:|---:|---:|---:|---:|
| YOLOv8s | 25 / 50 / 100% | kiểm thử, ngoài | | | | | |
| RT-DETR-L | 25 / 50 / 100% | kiểm thử, ngoài | | | | | |

Mỗi bảng ghi: cấu hình, phiên bản thư viện, phần cứng, ngưỡng confidence dùng cho P/R, NMS IoU.
