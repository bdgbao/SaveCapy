# Kết quả thực nghiệm và phân tích (bản nháp, §4)

**Nguồn số liệu:** nhánh `experiments_and_results` @ `3594d53` (PR #3 chưa merge). **Lượt chính (lượt 2):** `experiment/repeat/` (`metrics.csv`, `latency.csv`, `latency_raw.csv`, `telemetry.csv`, ảnh `repeat/*.jpg`). **Lượt trước (lượt 1):** `experiment/recheck/fixed_pr.csv`, `experiment/comparison.csv`, `experiment/RT-DETR/corrected/metrics.csv`, `experiment/ranked_samples/YOLOv8_*.json`. **Lỗi theo từng box (lượt 2):** `experiment/repeat/capybara_box_errors.csv` @ `25ebf8a`. Mã đối chiếu: Ultralytics 8.4.226.

**Mức kiểm chứng:** đã tự cộng lại TP/FN và tính lại Precision, Recall của cả 18 dòng lượt 2 (khớp 256, 265 và 1.061 box thật), tính lại trung vị độ trễ từ `latency_raw.csv` (1.200 mẫu) và tự tính các bảng dưới đây từ CSV. Đã xem 20 ảnh đúng/sai của lượt 2 (`YOLOv8_100.jpg`, `RT-DETR_100.jpg`). **Chưa chạy lại** huấn luyện hay đánh giá (thư mục `runs/` không có trong repo), chưa đối chiếu telemetry. Các số do BDGB báo cáo.

**Vì sao lấy lượt 2 làm chính:** cả hai mô hình được huấn luyện lại cùng lúc, cùng giao thức, trong cùng một phiên; có SHA-256 checkpoint, telemetry nguồn điện, đo tốc độ xoay thứ tự trong cùng phiên, và ảnh đúng/sai sinh từ chính checkpoint này. Lượt 1 có RT-DETR-L đã sửa nhưng YOLOv8s là lượt chạy cũ, và ảnh RT-DETR-L cũ không dùng được. Lượt 1 được giữ để đo độ dao động giữa hai lần chạy (mục 3).

## 1. Thiết lập so sánh

- Cùng dữ liệu: 3 mức huấn luyện lồng nhau (778 / 1.556 / 3.111 ảnh), cùng 134 ảnh validation, 134 ảnh test (265 box) và 912 ảnh ngoài (1.061 box); test không dùng để chỉnh mô hình.
- Cùng cấu hình huấn luyện: 10 epoch, ảnh 256, batch 8, AdamW, `lr0` = 1e-4, 1 epoch khởi động, seed 42, FP32, `deterministic=false`; mỗi mức khởi tạo lại từ trọng số COCO.
- **Khác biệt duy nhất đã biết:** `warmup_bias_lr`. RT-DETR-L dùng 1e-4; mặc định 0,1 làm RT-DETR-L sụp ở 25% và 50% (mAP50–95 validation khoảng 0,03–0,05, so với khoảng 0,47–0,48 sau khi hạ). YOLOv8s giữ 0,1 và học bình thường; **chưa đối chứng** YOLOv8s với 1e-4.
- Precision và Recall: ngưỡng confidence chọn để F1 cao nhất trên validation rồi giữ nguyên cho test và bộ ngoài; ghép một–một theo confidence, IoU ≥ 0,5. mAP tính bằng Ultralytics (conf 0,001, NMS IoU 0,7 cho YOLOv8s).
- Ngưỡng của hai mô hình **không so sánh trực tiếp được** vì thang điểm khác nhau; ngưỡng còn thay đổi theo lượt chạy (YOLOv8s ở 100%: 0,426 ở lượt 1, 0,603 ở lượt 2).

## 2. Kết quả (lượt 2)

Khoảng tin cậy 95% (Wilson) tính theo số box, coi các box độc lập. Các box cùng ảnh có tương quan, nên khoảng thực tế rộng hơn; dùng chúng để thấy cỡ nhiễu, không phải suy luận thống kê chặt.

### 2.1 Tập kiểm thử (134 ảnh, 265 box)

| Mô hình | Train | Ngưỡng | TP | FP | FN | Precision [95% CI] | Recall [95% CI] | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| YOLOv8s | 25% | 0,351 | 209 | 51 | 56 | 0,804 [0,751; 0,848] | 0,789 [0,736; 0,834] | 0,824 | 0,482 |
| YOLOv8s | 50% | 0,456 | 199 | 20 | 66 | 0,909 [0,863; 0,940] | 0,751 [0,696; 0,799] | 0,827 | 0,492 |
| YOLOv8s | 100% | 0,603 | 194 | 19 | 71 | 0,911 [0,865; 0,942] | 0,732 [0,676; 0,782] | 0,859 | 0,527 |
| RT-DETR-L | 25% | 0,574 | 219 | 39 | 46 | 0,849 [0,800; 0,887] | 0,826 [0,776; 0,867] | 0,852 | 0,488 |
| RT-DETR-L | 50% | 0,659 | 217 | 28 | 48 | 0,886 [0,840; 0,920] | 0,819 [0,768; 0,861] | 0,862 | 0,514 |
| RT-DETR-L | 100% | 0,632 | 224 | 33 | 41 | 0,872 [0,825; 0,907] | 0,845 [0,797; 0,884] | 0,866 | 0,528 |

### 2.2 Bộ ngoài Hydrochoerus (912 ảnh, 1.061 box)

| Mô hình | Train | Ngưỡng | TP | FP | FN | Precision [95% CI] | Recall [95% CI] | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| YOLOv8s | 25% | 0,351 | 993 | 174 | 68 | 0,851 [0,829; 0,870] | 0,936 [0,920; 0,949] | 0,937 | 0,671 |
| YOLOv8s | 50% | 0,456 | 1007 | 134 | 54 | 0,883 [0,863; 0,900] | 0,949 [0,934; 0,961] | 0,953 | 0,696 |
| YOLOv8s | 100% | 0,603 | 983 | 94 | 78 | 0,913 [0,894; 0,928] | 0,926 [0,909; 0,941] | 0,953 | 0,726 |
| RT-DETR-L | 25% | 0,574 | 992 | 203 | 69 | 0,830 [0,808; 0,850] | 0,935 [0,919; 0,948] | 0,933 | 0,732 |
| RT-DETR-L | 50% | 0,659 | 1023 | 166 | 38 | 0,860 [0,840; 0,879] | 0,964 [0,951; 0,974] | 0,952 | 0,751 |
| RT-DETR-L | 100% | 0,632 | 1023 | 168 | 38 | 0,859 [0,838; 0,878] | 0,964 [0,951; 0,974] | 0,948 | 0,751 |

mAP không phụ thuộc ngưỡng confidence.

### 2.3 Nhận xét có căn cứ

1. **Trên tập kiểm thử, hai mô hình ngang nhau về mAP.** Ở 100%, mAP50 là 0,859 (YOLOv8s) và 0,866 (RT-DETR-L), mAP50–95 là 0,527 và 0,528. Ở 25% và 50%, RT-DETR-L nhỉnh hơn về mAP50 (0,852 so với 0,824; 0,862 so với 0,827) nhưng chênh lệch này cùng cỡ dao động giữa hai lần chạy (mục 3), nên không kết luận được. Recall của RT-DETR-L cao hơn ở cả ba mức (0,826 / 0,819 / 0,845 so với 0,789 / 0,751 / 0,732) và Precision thấp hơn ở 50% và 100% (0,886 so với 0,909; 0,872 so với 0,911) nhưng cao hơn ở 25% (0,849 so với 0,804); do ngưỡng khác thang nên đây không phải bằng chứng mô hình nào "nhạy" hơn.
2. **Trên bộ ngoài, RT-DETR-L có mAP50–95 cao hơn ở cả ba mức, ở cả hai lượt chạy.** Lượt 2: 0,732 / 0,751 / 0,751 so với 0,671 / 0,696 / 0,726; lượt 1: 0,748 / 0,754 / 0,762 so với 0,687 / 0,698 / 0,732. Chênh lệch ở lượt 2 (0,025 đến 0,061) lớn hơn dao động giữa hai lượt của từng mô hình (tối đa 0,016). mAP50 gần như bằng nhau (chênh dưới 0,02). Điều này gợi ý RT-DETR-L định vị khung chính xác hơn, vì mAP50–95 phạt sai số vị trí. Bộ ngoài có khung bao lớn hơn (trung vị 19,9% diện tích ảnh so với 12,0% ở huấn luyện); chưa kiểm tra xem lợi thế có phụ thuộc kích thước khung hay không.
3. **Ảnh hưởng của lượng dữ liệu nhỏ và không đồng nhất.** Từ 25% lên 100%, mAP50 test của YOLOv8s tăng 0,824 lên 0,859 (lượt 1: 0,806 lên 0,862); RT-DETR-L tăng 0,852 lên 0,866 (lượt 1: 0,861 lên 0,864). mAP50–95 tăng ở cả hai (khoảng 0,045 ở YOLOv8s, 0,040 ở RT-DETR-L). Mức 50% và 100% có thêm 470 ảnh trạm bẫy ảnh mà 25% không có, nên so 25% với 50% còn lẫn thay đổi thành phần cảnh; test không chứa ảnh trạm bẫy ảnh nên lợi ích trực tiếp của nhóm này lên test không đo được.

## 3. Độ dao động giữa hai lần chạy cùng cấu hình

Hai lượt cùng seed 42, cùng cấu hình, `deterministic=false`; mỗi mô hình và mỗi mức huấn luyện lại từ đầu.

### 3.1 Tập kiểm thử

| Mô hình | Train | mAP50 lượt 1 | mAP50 lượt 2 | Chênh | mAP50–95 lượt 1 | mAP50–95 lượt 2 | Chênh |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8s | 25% | 0,806 | 0,824 | +0,018 | 0,485 | 0,482 | -0,003 |
| YOLOv8s | 50% | 0,840 | 0,827 | -0,013 | 0,491 | 0,492 | +0,001 |
| YOLOv8s | 100% | 0,862 | 0,859 | -0,003 | 0,525 | 0,527 | +0,003 |
| RT-DETR-L | 25% | 0,861 | 0,852 | -0,009 | 0,486 | 0,488 | +0,002 |
| RT-DETR-L | 50% | 0,844 | 0,862 | +0,019 | 0,505 | 0,514 | +0,009 |
| RT-DETR-L | 100% | 0,864 | 0,866 | +0,002 | 0,530 | 0,528 | -0,003 |

### 3.2 Bộ ngoài

| Mô hình | Train | mAP50 lượt 1 | mAP50 lượt 2 | Chênh | mAP50–95 lượt 1 | mAP50–95 lượt 2 | Chênh |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8s | 25% | 0,935 | 0,937 | +0,002 | 0,687 | 0,671 | -0,016 |
| YOLOv8s | 50% | 0,953 | 0,953 | +0,000 | 0,698 | 0,696 | -0,002 |
| YOLOv8s | 100% | 0,957 | 0,953 | -0,004 | 0,732 | 0,726 | -0,006 |
| RT-DETR-L | 25% | 0,949 | 0,933 | -0,016 | 0,748 | 0,732 | -0,016 |
| RT-DETR-L | 50% | 0,951 | 0,952 | +0,001 | 0,754 | 0,751 | -0,003 |
| RT-DETR-L | 100% | 0,953 | 0,948 | -0,004 | 0,762 | 0,751 | -0,011 |

- Trên test, mAP50 lệch giữa hai lượt tới 0,019 (trung bình 0,011); mAP50–95 lệch tới 0,009. Trên bộ ngoài, mAP50 lệch tới 0,016 và mAP50–95 tới 0,016.
- **Hệ quả:** chênh lệch dưới khoảng 0,02 giữa hai mô hình trên test không phân biệt được với nhiễu giữa các lần chạy. Thứ tự "mô hình nào hơn" ở mAP50 của mức 25% và 50% đổi chiều giữa hai lượt.
- Đây chỉ là hai lần chạy mỗi cấu hình; không đủ để ước lượng độ lệch chuẩn chắc chắn.

## 4. Chất lượng và chi phí

- **Tốc độ (lượt 2).** Đo xoay thứ tự trong cùng một phiên (40 ảnh capybara, 5 lượt, khởi động 12 ảnh, batch 1, đồng bộ CUDA, 1.200 mẫu). Gộp ba mức, trung vị **suy luận 6,0 ms (YOLOv8s)** và **20,8 ms (RT-DETR-L)**, tức khoảng **3,5 lần**; **tổng** (gồm tiền và hậu xử lý) **7,6 ms** và **21,8 ms**, khoảng **2,9 lần**. Hậu xử lý của YOLOv8s (khoảng 0,95 ms, gồm NMS) lớn hơn của RT-DETR-L (khoảng 0,33 ms, không NMS), nhưng không đủ để bù chênh lệch suy luận.
- **Thời gian huấn luyện (10 epoch, lượt 2).** Ở 100% dữ liệu: YOLOv8s 235 s, RT-DETR-L 1.304 s, khoảng 5,6 lần; ở 25%: 59 s và 353 s.
- **Kích thước mô hình.** Theo tài liệu Ultralytics (độ phân giải 640, chưa đo lại ở 256): YOLOv8s khoảng 11,2 triệu tham số và 28,6 GFLOPs; RT-DETR-L khoảng 32 triệu tham số và 110 GFLOPs.
- **Giới hạn của số đo tốc độ:** GPU laptop; số ms tuyệt đối chỉ có nghĩa trong phiên đo (lượt 1 ở phiên khác từng cho số lớn hơn nhiều, nên không so ms giữa các phiên). Chỉ dùng tỉ lệ trong cùng một phiên.
- **Kết hợp:** trên dữ liệu này, RT-DETR-L không cho mAP vượt trội trên tập kiểm thử nhưng chậm khoảng 3 lần khi suy luận, khoảng 5,6 lần khi huấn luyện, và lớn khoảng 3 lần về tham số; lợi thế chỉ thấy ở mAP50–95 trên bộ ngoài.

## 5. Phân tích lỗi

### 5.1 Phân tích định lượng theo từng box (lượt 2, cả hai mô hình)

Nguồn: `experiment/repeat/capybara_box_errors.csv` do BDGB xuất (commit `25ebf8a`, script `export_repeat_errors.py`), 134 ảnh test, 265 box thật. Mỗi dòng là một dự đoán thừa (FP) hoặc một box thật bị bỏ sót (FN) của một cấu hình. Số FP và FN của cả sáu cấu hình **khớp với `metrics.csv`**, nên file này nhất quán với bảng mục 2.1. Ngưỡng confidence là ngưỡng F1-max chọn trên validation (cột `threshold`), không phải 0,25 như ảnh đúng/sai ở 5.2; đối chiếu TP/FP/FN dùng IoU ≥ 0,5. TP = 265 − FN.

| Mô hình | Train | FP | FN | Ảnh có lỗi (trên 134) |
|---|---:|---:|---:|---:|
| YOLOv8s | 25% | 51 | 56 | 49 |
| YOLOv8s | 50% | 20 | 66 | 45 |
| YOLOv8s | 100% | 19 | 71 | 43 |
| RT-DETR-L | 25% | 39 | 46 | 40 |
| RT-DETR-L | 50% | 28 | 48 | 41 |
| RT-DETR-L | 100% | 33 | 41 | 34 |

**Bỏ sót theo diện tích box thật** (số box bị sót; tổng số box trong ngoặc):

| Diện tích box thật | Box | YOLOv8s 25/50/100% | RT-DETR-L 25/50/100% |
|---|---:|---:|---:|
| Dưới 2% diện tích ảnh | 20 | 18 / 18 / 19 | 14 / 13 / 13 |
| 2% đến 10% | 80 | 28 / 31 / 36 | 24 / 26 / 18 |
| 10% đến 30% | 88 | 10 / 14 / 14 | 7 / 8 / 10 |
| Trên 30% | 77 | 0 / 3 / 2 | 1 / 1 / 0 |

**Bỏ sót theo số capybara trong ảnh:**

| Số box thật trong ảnh | Box | YOLOv8s 25/50/100% | RT-DETR-L 25/50/100% |
|---|---:|---:|---:|
| 1 | 75 | 3 / 5 / 5 | 2 / 4 / 1 |
| 2–3 | 102 | 21 / 20 / 25 | 14 / 16 / 15 |
| 4 trở lên | 88 | 32 / 41 / 41 | 30 / 28 / 25 |

**Loại lỗi** theo IoU lớn nhất với phía đối diện (dưới 0,1 / từ 0,1 đến dưới 0,5 / từ 0,5 trở lên):

| Cấu hình | FN: không có dự đoán gần | FN: dự đoán lệch vị trí | FN: IoU ≥ 0,5 nhưng không ghép được | FP: không có box thật gần | FP: lệch vị trí | FP: IoU ≥ 0,5 (trùng lặp) |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8s 25% | 27 | 26 | 3 | 21 | 26 | 4 |
| YOLOv8s 50% | 40 | 24 | 2 | 10 | 8 | 2 |
| YOLOv8s 100% | 43 | 26 | 2 | 7 | 11 | 1 |
| RT-DETR-L 25% | 17 | 26 | 3 | 19 | 19 | 1 |
| RT-DETR-L 50% | 18 | 27 | 3 | 10 | 17 | 1 |
| RT-DETR-L 100% | 9 | 30 | 2 | 10 | 22 | 1 |

- **Cả hai mô hình bỏ sót chủ yếu box nhỏ.** Ở 100%, box dưới 2% diện tích bị sót 19/20 (YOLOv8s) và 13/20 (RT-DETR-L); box trên 30% gần như không bị sót (2/77 và 0/77).
- **Cả hai mô hình bỏ sót nhiều hơn ở ảnh đông.** Ở 100%, ảnh từ 4 capybara bị sót 41/88 (47%) với YOLOv8s và 25/88 (28%) với RT-DETR-L; ảnh một capybara chỉ 5/75 và 1/75. Kích thước và mật độ chồng lên nhau (đàn đông thường có box nhỏ hơn), nên chưa tách được ảnh hưởng riêng.
- **Khác biệt giữa hai mô hình ở lượt 2:** RT-DETR-L có ít FN hơn ở cả ba mức dữ liệu (46/48/41 so với 56/66/71), phần lớn ở nhóm box 2–10% (18 so với 36 ở 100%) và ảnh đông. Kiểu lỗi cũng khác: FN của YOLOv8s ở 50% và 100% chủ yếu là "không có dự đoán nào gần" (40/66 và 43/71), còn FN của RT-DETR-L ở 100% chủ yếu là dự đoán có nhưng lệch vị trí (30/41). Điều này phù hợp với mAP@0.5:0.95 cao hơn của RT-DETR-L trên bộ ngoài, nhưng chỉ là một quan sát từ một lượt chạy.
- **FP không có chiều nhất quán.** RT-DETR-L ít FP hơn ở 25% (39 so với 51) nhưng nhiều hơn ở 50% và 100% (28 so với 20; 33 so với 19). Ở 100%, FP của RT-DETR-L tập trung vào vài ảnh (ảnh 321 một mình có 6 FP) và đa số lệch vị trí (22/33); diện tích trung vị của FP là 8,1% ảnh (RT-DETR-L) và 16,2% ảnh (YOLOv8s).
- **Lưu ý khi so FN/FP giữa hai mô hình:** mỗi mô hình có ngưỡng F1-max riêng, và đổi ngưỡng làm FN và FP đổi chiều ngược nhau, nên số FN/FP là kết quả của cặp (mô hình, ngưỡng), không phải của riêng kiến trúc. Chỉ một lượt chạy cho mỗi cấu hình, và dao động giữa hai lượt (mục 3) chưa được áp dụng cho các số đếm này.
- **15 ảnh có ít nhất một FN ở cả sáu cấu hình:** 57, 66, 69, 212, 301, 304, 321, 391, 393, 402, 426, 499, 529, 547, 589. BDGB rà thêm và xác nhận 19 ảnh bị FP hoặc FN ở cả sáu cấu hình (`experiment/repeat/review/README.md`). **Lượt 2 dùng đủ 134 ảnh với nhãn gốc.** **Ghi chú về nhãn:** nhãn ảnh 16 được mở rộng sau lượt 2 (khung ban đầu bỏ phần thân sau); các bảng trong tài liệu này dùng nhãn trước hiệu đính. Việc đổi nhãn ảnh hưởng tối đa một khung trên 265 (Recall và Precision đổi tối đa khoảng 0,004), nhỏ hơn nhiều so với dao động giữa hai lượt chạy, nên không đổi kết luận; chưa đánh giá lại với nhãn mới. Lý do giữ ảnh khó là ảnh mô hình làm kém là phần khó thật của tập test (vật nhỏ, đàn đông, che khuất, phản chiếu), và loại chúng sẽ làm đổi độ khó của phép đo. Hai ca 16 và 632 được báo cáo như mơ hồ về phạm vi khung, không phải lý do để sửa số.

### 5.2 Quan sát định tính trên ảnh đúng/sai (lượt 2, 100% dữ liệu)

Nguồn: `repeat/YOLOv8_100.jpg`, `repeat/RT-DETR_100.jpg` (5 ảnh tốt nhất và 5 ảnh kém nhất theo F1, confidence 0,25), và các ảnh so sánh `gt_*.png` / `prediction_*.png` do BDGB gửi cho ảnh 16, 258, 632. **Đây là quan sát trên một số ảnh chọn theo mức tốt/kém, không đại diện cho toàn bộ test.**

- **Ảnh tốt:** cả hai mô hình khớp rất sát (IoU 0,96–0,98) trên ảnh chỉ có một capybara lớn, rõ nét, bất kể màu hay ảnh xám.
- **Ảnh kém chung của cả hai mô hình:** ảnh 321 (nhiều capybara nhỏ ở xa trên mặt nước, ảnh xám) bị sót 7/7 ở cả hai mô hình; YOLOv8s không có dự đoán nào chồng lên box thật, còn RT-DETR-L có 6 FP lệch vị trí (IoU lớn nhất 0,43). Ảnh 304 (nhóm nhỏ trong nước): cả hai bỏ sót gần hết (YOLOv8s 6, RT-DETR-L 5 box). Phù hợp với kết quả định lượng: vật nhỏ và đàn đông là điểm yếu.
- **Ảnh 16 và 632 là trường hợp suýt đạt ngưỡng IoU, không phải lệch nhãn.** Theo file lỗi, ở 100% IoU của cặp FP/FN ở ảnh 16 là 0,498 (YOLOv8s) và 0,425 (RT-DETR-L), ở ảnh 632 là 0,491 (YOLOv8s); mỗi trường hợp bị tính vừa một FP vừa một FN. Nhìn ảnh: ở ảnh 16 khung nhãn chỉ bao đầu và thân trước, còn dự đoán bao cả thân; ở ảnh 632 con vật có bóng phản chiếu trên mặt nước, nhãn chỉ bao con thật còn dự đoán của YOLOv8s ở 100% bao cả bóng (ở 25% và 50% cả hai mô hình đều bao cả bóng). Đây là mơ hồ về phạm vi khung (có tính phần thân sau, có tính bóng phản chiếu), không phải ảnh bị lật hay khung bị dịch. *Ghi chú sửa:* bản nháp trước viết "IoU bằng 0" và "nghi lệch nhãn"; đó là đọc từ ảnh ở ngưỡng 0,25 và không đúng với số trong file lỗi.
- **Ảnh 258 (nghi lật gương trước đây) không có dấu hiệu lật.** Ảnh có 4 capybara, trong đó 3 con nhỏ che nhau. YOLOv8s ở 50% bỏ sót 2 con, cả hai mô hình ở 100% bỏ sót 1 con nhỏ trong nhóm che khuất (IoU lớn nhất với dự đoán 0,14 và 0,10). Đây là lỗi do che khuất và mật độ.
- **Về dự đoán thừa trên vật không phải capybara:** bản nháp trước nêu ảnh 539 (gà, vịt) có 7 FP và ảnh 567 (nền nhiễu) có 8 FP ở RT-DETR-L. Các số đó đọc từ ảnh ở confidence 0,25. Ở ngưỡng F1-max cố định (file lỗi), ảnh 539 chỉ còn 2 FP (RT-DETR-L) và 1 FP (YOLOv8s) và ảnh 567 không có lỗi. Do đó **không còn cơ sở để nói RT-DETR-L sinh nhiều FP hơn trên vật không phải capybara**; nhận xét này đã được rút lại.

## 6. Hạn chế

- **Mẫu nhỏ, hai lần chạy.** Test chỉ 134 ảnh (265 box); mỗi cấu hình chạy hai lần (`deterministic=false`), mAP50 lệch tới 0,019 giữa hai lần. Chênh lệch dưới khoảng 0,02 giữa hai mô hình không đủ để kết luận mô hình nào tốt hơn.
- **Thời gian huấn luyện ngắn** (10 epoch). Kết quả áp dụng cho cấu hình và ngân sách này.
- **Cấu hình không đối xứng:** chỉ `warmup_bias_lr` của RT-DETR-L được sửa; chưa đối chứng YOLOv8s (xem mục 1). Có thể chạy thêm nếu còn thời gian GPU.
- **Tốc độ chỉ có nghĩa tương đối** vì GPU laptop; chỉ dùng tỉ lệ đo cùng phiên.
- **Không có ảnh nền** nên không đo được báo động giả trên cảnh vắng capybara; **mọi ảnh ngoài đều có capybara.**
- **Nhãn chưa được gán lại độc lập;** phạm vi khung không nhất quán ở một số ảnh (thân sau ở ảnh 16, bóng phản chiếu ở ảnh 632; mục 5.2), chưa có rà soát toàn bộ.
- **Thành phần cảnh thay đổi giữa các mức dữ liệu** (470 ảnh trạm bẫy ảnh chỉ có từ 50%).
- **Chưa đối chứng tính tổng quát giữa các nguồn dữ liệu ngoài một bộ ngoài;** không kết luận về miền khác (video, loài khác, camera khác).
- **Phân tích lỗi dựa trên một lượt chạy:** số FN/FP theo box chỉ có cho lượt 2, ở ngưỡng F1-max riêng của từng mô hình; chưa có độ dao động giữa các lần chạy cho các số đếm này, và chưa tách được ảnh hưởng của kích thước box khỏi mật độ.

## 7. Kết luận trong phạm vi đã đo

- Với tập dữ liệu, cấu hình và ngân sách huấn luyện này, **YOLOv8s và RT-DETR-L đạt mAP tương đương trên tập kiểm thử**, và RT-DETR-L cho mAP50–95 cao hơn trên bộ ngoài (nhất quán ở cả hai lượt chạy). YOLOv8s suy luận nhanh hơn khoảng 3 lần, huấn luyện nhanh hơn khoảng 5,6 lần và nhỏ hơn khoảng 3 lần.
- Lỗi bỏ sót tập trung ở vật thể nhỏ và ảnh đông ở cả hai mô hình (lượt 2, từng box). RT-DETR-L có ít FN hơn ở cả ba mức dữ liệu, kiểu lỗi chủ yếu là lệch vị trí, còn YOLOv8s chủ yếu là không có dự đoán gần; đây là kết quả của một lượt chạy.
- **Không kết luận được:** mô hình nào vượt trội về mAP trên test (chênh lệch trong vùng nhiễu giữa các lần chạy); ảnh hưởng của learning rate khởi động lên YOLOv8s; hành vi khi huấn luyện lâu hơn; báo động giả trên cảnh vắng capybara; tính tổng quát sang video hoặc miền khác; mô hình nào sinh nhiều FP hơn (không có chiều nhất quán giữa các mức dữ liệu).
- Hướng phát triển: video và đếm đàn, thêm ảnh nền, tập kiểm thử gán nhãn lại độc lập, nhiều seed và huấn luyện lâu hơn, đối chứng `warmup_bias_lr` cho YOLOv8s, xuất ONNX.

## 8. Việc còn thiếu

1. ~~BDGB xuất danh sách lỗi theo từng box, lượt 2~~ — đã có (`25ebf8a`).
2. ~~Rà 15 ảnh sai và quyết định tập test sạch~~ — đã xong (09/12): giữ tập test 134 ảnh. Nếu muốn bản hiệu đính, phải rà độc lập toàn bộ 134 ảnh và báo song song hai phiên bản; chưa làm.
3. (Tùy chọn) ba lượt YOLOv8s với `warmup_bias_lr` = 1e-4 để đối chứng.
4. Demo đã có hướng dẫn và ảnh trong mục 4.7. Nộp kèm SaveCapy-checkpoints.zip, giải nén tại gốc repo. Đã thử ảnh 632 trên GPU và CPU cùng máy, cần xác nhận trên máy thứ hai. Thí nghiệm bổ sung ở mục 4.4 vẫn là việc riêng.
