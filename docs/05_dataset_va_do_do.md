# Dataset và độ đo

Nguồn số liệu: `data/DATASET_SUMMARY.md`, `data/protocol/` (nhánh `main` @ `dfadf0f`, tự kiểm tra lại từ các danh sách ảnh ngày 08/12) và `experiment/` (nhánh `experiments_and_results` @ `8687e71`, chưa merge). Mã đối chiếu: Ultralytics 8.4.226. Số liệu nào chưa được kiểm tra lại độc lập thì ghi rõ.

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

*Chưa có quy tắc cho:* vật bị che hoặc bị cắt, đàn dính nhau, và các đối tượng dễ nhầm (tượng, tranh, thú bông, nutria, lợn). Cần BDGB cho biết nhãn Roboflow xử lý các trường hợp này ra sao, hoặc nêu rõ là chưa kiểm tra.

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

### 2.2 Cách Ultralytics báo Precision và Recall

Precision và Recall trong bảng kết quả không phải ở ngưỡng cố định. Ultralytics quét confidence rồi lấy giá trị tại điểm **F1 trung bình cao nhất sau khi làm trơn** (`ap_per_class`, `utils/metrics.py:926-927`). Điểm này được chọn **trên chính tập đang đánh giá**.

Hệ quả: P/R ở bảng kiểm thử chưa phải thước đo "chọn ngưỡng trên xác thực rồi đánh giá trên kiểm thử". Thiết kế đề xuất: chọn ngưỡng $c^*$ tối đa hóa F1 trên **xác thực**, rồi báo P/R trên kiểm thử và bộ ngoài tại đúng $c^*$. mAP không bị ảnh hưởng vì không phụ thuộc một ngưỡng.

Cấu hình đánh giá của BDGB (`experiment/common.py`): confidence 0,001 (để vẽ đủ đường P–R), NMS IoU 0,7 (mặc định khi val), kích thước 256, batch 1.

### 2.3 Đo tốc độ

Ultralytics tách thời gian mỗi ảnh thành tiền xử lý, suy luận và hậu xử lý (NMS với YOLOv8; lọc top-k với RT-DETR). Nên báo **tổng ba thành phần** và ghi rõ có gồm hậu xử lý hay không, vì NMS chỉ có ở YOLOv8.

Điều kiện: cùng một GPU (RTX 5050 Laptop), batch 1, FP32, cùng kích thước ảnh 256, chạy tuần tự.

**Cảnh báo chất lượng số liệu hiện có:** YOLOv8s ở mức 100% đo 12,6 ms còn ở mức 25% đo 32,6 ms, dù là cùng kiến trúc và cùng kích thước ảnh. Độ dao động này lớn hơn chênh lệch giữa hai mô hình, nên số tốc độ hiện tại chưa dùng để so sánh. Cách đo đề xuất: chạy khởi động trước (bỏ vài chục ảnh đầu), lặp ít nhất 5 lần, báo trung vị và khoảng dao động; lấy checkpoint 100% cho phép so tốc độ, vì tốc độ suy luận không phụ thuộc lượng dữ liệu huấn luyện.

### 2.4 Khảo sát 25% / 50% / 100% dữ liệu huấn luyện

- Ba mức lồng nhau 25% ⊂ 50% ⊂ 100% (778 / 1.556 / 3.111 ảnh), lấy mẫu theo nhóm, hạt giống 42; xác thực và kiểm thử giữ nguyên.
- Cùng cấu hình huấn luyện cho cả sáu lượt (10 epoch, ảnh 256, batch 8, AdamW 1e-4, hạt giống 42).
- Chọn checkpoint theo fitness của Ultralytics trên xác thực; kiểm thử không dùng để chỉnh mô hình.
- Một hạt giống và 10 epoch: chưa đo được độ biến thiên giữa các lần chạy. RT-DETR ở 25% và 50% gần như không học được (mAP@0.5 = 0,056 và 0,085 trên kiểm thử), nhiều khả năng do chưa hội tụ trong 10 epoch; không kết luận đó là hạn chế của kiến trúc.

### 2.5 Phân loại lỗi để phân tích (mục 4.3 và 5)

| Loại | Định nghĩa (ngưỡng IoU ghép 0,5; confidence minh họa 0,25) |
|---|---|
| Bỏ sót (FN) | Box thật không có dự đoán ghép |
| Báo thừa (FP) | Dự đoán không ghép được với box thật nào |
| Định vị sai | Có dự đoán trùm lên đối tượng nhưng IoU dưới ngưỡng |
| Nhóm điều kiện ảnh | Đàn đông, bị che, đối tượng nhỏ, ảnh hồng ngoại, ảnh trạm bẫy |

Lưu ý khi chú thích ảnh minh họa: ảnh YOLOv8s do `examples.py` và `ranked_samples.py` sinh ra dùng NMS IoU 0,5 (mặc định khi predict), còn số liệu val/test dùng 0,7. Báo cáo phải ghi đúng giá trị này, hoặc sinh lại ảnh với `iou=0.7`.

### 2.6 Mẫu bảng kết quả

| Mô hình | Train | Tập đánh giá | Precision | Recall | mAP50 | mAP50–95 | Tốc độ (ms/ảnh, trung vị) |
|---|---:|---|---:|---:|---:|---:|---:|
| YOLOv8s | 25 / 50 / 100% | kiểm thử, ngoài | | | | | |
| RT-DETR-L | 25 / 50 / 100% | kiểm thử, ngoài | | | | | |

Mỗi bảng ghi: cấu hình, phiên bản thư viện, phần cứng, ngưỡng confidence dùng cho P/R, NMS IoU.
