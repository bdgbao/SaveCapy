# Kết quả thực nghiệm và phân tích (bản nháp, §4)

**Nguồn số liệu:** nhánh `experiments_and_results` @ `c3ef26e` (PR #3 chưa merge): `experiment/recheck/fixed_pr.csv`, `experiment/comparison.csv`, `experiment/RT-DETR/corrected/metrics.csv`, `experiment/recheck/latency.csv`, `experiment/ranked_samples/YOLOv8_*.json`. Mã đối chiếu: Ultralytics 8.4.226.

**Mức kiểm chứng:** đã tự cộng lại TP/FP/FN và tính lại Precision, Recall của cả 9 dòng RT-DETR-L đã sửa (khớp 256, 265 và 1.061 box thật), và tự tính lại các bảng dưới đây từ CSV. **Chưa chạy lại** huấn luyện hay đánh giá (thư mục `runs/` không có trong repo). Các số do BDGB báo cáo.

## 1. Thiết lập so sánh

- Cùng dữ liệu: 3 mức huấn luyện lồng nhau (778 / 1.556 / 3.111 ảnh), cùng 134 ảnh validation, 134 ảnh test (265 box) và 912 ảnh ngoài (1.061 box); test không dùng để chỉnh mô hình.
- Cùng cấu hình huấn luyện: 10 epoch, ảnh 256, batch 8, AdamW, `lr0` = 1e-4, 1 epoch khởi động, seed 42, FP32.
- **Khác biệt duy nhất đã biết:** `warmup_bias_lr`. RT-DETR-L dùng 1e-4; mặc định 0,1 làm huấn luyện RT-DETR-L sụp (mAP50–95 validation khoảng 0,03–0,05 ở 25% và 50%, so với khoảng 0,47–0,48 sau khi hạ). YOLOv8s giữ mặc định 0,1 và học bình thường; **chưa đối chứng** YOLOv8s với 1e-4.
- Precision và Recall: ngưỡng confidence chọn để F1 cao nhất trên validation rồi giữ nguyên cho test và bộ ngoài; ghép một–một theo confidence, IoU ≥ 0,5. mAP tính bằng Ultralytics (conf 0,001, NMS IoU 0,7 cho YOLOv8s).
- Ngưỡng của hai mô hình **không so sánh trực tiếp được**, vì điểm tin cậy của hai kiến trúc có thang khác nhau.

## 2. Kết quả

Khoảng tin cậy 95% (Wilson) tính theo số box, coi các box độc lập. Các box cùng ảnh có tương quan, nên khoảng thực tế rộng hơn; dùng chúng để thấy cỡ nhiễu, không phải suy luận thống kê chặt.

### 2.1 Tập kiểm thử (134 ảnh, 265 box)

| Mô hình | Train | Ngưỡng | TP | FP | FN | Precision [95% CI] | Recall [95% CI] | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| YOLOv8s | 25% | 0,392 | 196 | 43 | 69 | 0,820 [0,766; 0,864] | 0,740 [0,684; 0,789] | 0,806 | 0,485 |
| YOLOv8s | 50% | 0,554 | 187 | 23 | 78 | 0,890 [0,841; 0,926] | 0,706 [0,648; 0,757] | 0,840 | 0,491 |
| YOLOv8s | 100% | 0,426 | 207 | 24 | 58 | 0,896 [0,850; 0,929] | 0,781 [0,728; 0,827] | 0,862 | 0,525 |
| RT-DETR-L | 25% | 0,682 | 214 | 28 | 51 | 0,884 [0,838; 0,919] | 0,808 [0,756; 0,850] | 0,861 | 0,486 |
| RT-DETR-L | 50% | 0,627 | 210 | 28 | 55 | 0,882 [0,835; 0,917] | 0,792 [0,740; 0,837] | 0,844 | 0,505 |
| RT-DETR-L | 100% | 0,588 | 227 | 40 | 38 | 0,850 [0,802; 0,888] | 0,857 [0,809; 0,894] | 0,864 | 0,530 |

### 2.2 Bộ ngoài Hydrochoerus (912 ảnh, 1.061 box)

| Mô hình | Train | Ngưỡng | TP | FP | FN | Precision [95% CI] | Recall [95% CI] | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| YOLOv8s | 25% | 0,392 | 985 | 136 | 76 | 0,879 [0,858; 0,897] | 0,928 [0,911; 0,942] | 0,935 | 0,687 |
| YOLOv8s | 50% | 0,554 | 995 | 102 | 66 | 0,907 [0,888; 0,923] | 0,938 [0,922; 0,951] | 0,953 | 0,698 |
| YOLOv8s | 100% | 0,426 | 1010 | 151 | 51 | 0,870 [0,849; 0,888] | 0,952 [0,937; 0,963] | 0,957 | 0,732 |
| RT-DETR-L | 25% | 0,682 | 1016 | 142 | 45 | 0,877 [0,857; 0,895] | 0,958 [0,944; 0,968] | 0,949 | 0,748 |
| RT-DETR-L | 50% | 0,627 | 1025 | 181 | 36 | 0,850 [0,829; 0,869] | 0,966 [0,953; 0,975] | 0,951 | 0,754 |
| RT-DETR-L | 100% | 0,588 | 1024 | 205 | 37 | 0,833 [0,811; 0,853] | 0,965 [0,952; 0,975] | 0,953 | 0,762 |

mAP của YOLOv8s lấy từ lượt đánh giá gốc (`comparison.csv`). mAP không phụ thuộc ngưỡng confidence nên không bị ảnh hưởng bởi việc chọn lại ngưỡng cho P/R.

### 2.3 Nhận xét có căn cứ

1. **Trên tập kiểm thử, hai mô hình ngang nhau về mAP.** mAP50 chênh tối đa 0,055 (ở 25%) và chỉ 0,002 ở 100% (0,862 so với 0,864); mAP50–95 chênh tối đa 0,014. Các khoảng tin cậy của Precision và Recall chồng lên nhau ở hầu hết các cặp; chỉ riêng Recall ở 100% (0,781 so với 0,857) gần như tách khỏi nhau, và vẫn chỉ dựa trên 265 box.
2. **Trên bộ ngoài, RT-DETR-L có mAP50–95 cao hơn ở cả ba mức** (0,748 / 0,754 / 0,762 so với 0,687 / 0,698 / 0,732), trong khi mAP50 gần như bằng nhau (chênh dưới 0,015). Điều này gợi ý RT-DETR-L định vị khung chính xác hơn, vì mAP50–95 phạt sai số vị trí. Bộ ngoài có khung bao lớn hơn (trung vị 19,9% diện tích ảnh so với 12,0% ở tập huấn luyện); chưa kiểm tra xem lợi thế này có phụ thuộc kích thước khung hay không.
3. **Ảnh hưởng của lượng dữ liệu nhỏ và không đồng nhất.** Từ 25% lên 100%: YOLOv8s tăng mAP50 từ 0,806 lên 0,862 (và mAP50–95 từ 0,485 lên 0,525); RT-DETR-L gần như đi ngang ở mAP50 (0,861, 0,844, 0,864) và tăng mAP50–95 từ 0,486 lên 0,530. Mức 50% và 100% có thêm 470 ảnh trạm bẫy ảnh mà 25% không có, nên so 25% với 50% còn lẫn thay đổi thành phần cảnh. Test không chứa ảnh trạm bẫy ảnh, nên lợi ích trực tiếp của nhóm này lên test không đo được.
4. **Precision và Recall đánh đổi khác nhau giữa hai mô hình** tại các ngưỡng đã chọn: RT-DETR-L ở 100% có Recall cao hơn (0,857 so với 0,781) nhưng Precision thấp hơn (0,850 so với 0,896) trên test. Vì ngưỡng của hai mô hình không cùng thang, đây không phải bằng chứng rằng mô hình nào "nhạy" hơn; mAP là thước đo công bằng hơn.

## 3. Chất lượng và chi phí

- **Tốc độ.** Đo xen kẽ trong cùng một phiên (40 ảnh, 5 lượt, khởi động 12 ảnh; `recheck/latency.csv`), thời gian tổng trung vị khoảng **8,7 ms (YOLOv8s)** và **27,5 ms (RT-DETR-L gốc)**, tức RT-DETR-L chậm khoảng **3 lần**, không đổi theo mức dữ liệu. Phép đo RT-DETR-L đã sửa ở phiên khác cho khoảng 128 ms. Trong cùng một phiên, độ dao động hẹp (tứ phân vị 25–75 của suy luận 121–127 ms), nên chênh lệch nằm giữa các phiên. Giải thích khả dĩ là GPU laptop không giữ trạng thái ổn định giữa các lần chạy (giả thuyết, chưa kiểm chứng). **Chỉ so sánh số đo cùng phiên và báo tỉ lệ**; không dùng số ms tuyệt đối. Do RT-DETR-L đã sửa chưa được đo xen kẽ cùng YOLOv8s, tỉ lệ 3 lần suy ra từ checkpoint gốc cùng kiến trúc.
- **Kích thước mô hình.** Theo tài liệu Ultralytics (độ phân giải 640, chưa đo lại ở 256): YOLOv8s khoảng 11,2 triệu tham số và 28,6 GFLOPs; RT-DETR-L khoảng 32 triệu tham số và 110 GFLOPs.
- **Kết hợp:** trên dữ liệu này, RT-DETR-L không cho mAP vượt trội trên tập kiểm thử nhưng chậm khoảng 3 lần và lớn hơn khoảng 3 lần; lợi thế chỉ thấy ở mAP50–95 trên bộ ngoài.

## 4. Phân tích lỗi

Chỉ phân tích được định lượng cho **YOLOv8s** (từ `ranked_samples/YOLOv8_*.json`, ngưỡng confidence 0,25, NMS IoU 0,7, 134 ảnh test). Các số dưới đây tính ở ngưỡng 0,25 nên khác bảng 2.1.

**YOLOv8s ở 100% dữ liệu:** TP = 225, FP = 52, FN = 40; trong 134 ảnh, 94 ảnh không có lỗi, 33 ảnh có FP, 22 ảnh có FN.

| Nhóm theo diện tích box thật | Số box | Bị bỏ sót | Tỉ lệ |
|---|---:|---:|---:|
| Dưới 2% diện tích ảnh | 20 | 14 | 70% |
| 2% đến 10% | 80 | 17 | 21% |
| 10% đến 30% | 88 | 8 | 9% |
| Trên 30% | 77 | 1 | 1% |

| Số capybara trong ảnh | Số box | Bị bỏ sót | Tỉ lệ |
|---|---:|---:|---:|
| 1 | 75 | 2 | 3% |
| 2–3 | 102 | 16 | 16% |
| 4 trở lên | 88 | 22 | 25% |

- **Bỏ sót tập trung ở vật thể nhỏ và ở ảnh đông.** Box nhỏ hơn 2% diện tích ảnh bị bỏ sót 70%, còn box lớn hơn 30% gần như không bị bỏ sót (1/77). Ảnh có từ 4 capybara trở lên bị bỏ sót 25%, ảnh chỉ có 1 capybara chỉ 3%. Hai yếu tố này chồng lên nhau (đàn đông thường có box nhỏ hơn), nên chưa tách được ảnh hưởng riêng của từng yếu tố.
- **Dự đoán thừa (FP):** 52 dự đoán thừa, diện tích trung vị khoảng 10,6% ảnh, nghĩa là phần lớn không phải khung nhỏ vụn. Chưa phân loại được chúng là định vị sai (có đối tượng nhưng IoU thấp), đối tượng bị bỏ gán nhãn, hay vật dễ nhầm; cần xem ảnh.
- **Ảnh đúng/sai minh họa:** `experiment/ranked_samples/YOLOv8_*.jpg` (NMS IoU 0,7, ngưỡng 0,25, ghép IoU 0,5).

**Chưa làm được: phân tích lỗi cho RT-DETR-L đã sửa.** `ranked_samples.py` vẫn nạp checkpoint cũ ở `runs/train_*` (lượt `warmup_bias_lr` = 0,1), nên các ảnh `RT-DETR_*.jpg` hiện có **không** phản ánh mô hình đã sửa và không dùng được trong báo cáo. Cần BDGB sinh lại từ `runs/corrected/train_*`.

## 5. Hạn chế

- **Mẫu nhỏ, một seed.** Test chỉ 134 ảnh (265 box); mỗi cấu hình một lần chạy (`deterministic=false`). Chênh lệch vài điểm phần trăm giữa hai mô hình không đủ để kết luận mô hình nào tốt hơn.
- **Thời gian huấn luyện ngắn** (10 epoch). Kết quả áp dụng cho ngân sách và cấu hình này, không nên suy ra khi huấn luyện lâu hơn.
- **Cấu hình không đối xứng:** chỉ `warmup_bias_lr` của RT-DETR-L được sửa; chưa đối chứng YOLOv8s (xem mục 1). Có thể chạy thêm nếu còn thời gian GPU.
- **Tốc độ chỉ có nghĩa tương đối** vì GPU laptop không ổn định giữa các phiên.
- **Không có ảnh nền** nên không đo được báo động giả trên cảnh vắng capybara; **mọi ảnh ngoài đều có capybara.**
- **Nhãn chưa được gán lại độc lập;** chất lượng nhãn là giới hạn của mọi con số.
- **Thành phần cảnh thay đổi giữa các mức dữ liệu** (470 ảnh trạm bẫy ảnh chỉ có từ 50%).
- **Chưa đối chứng tính tổng quát giữa các nguồn dữ liệu ngoài một bộ ngoài;** không kết luận về miền khác (video, loài khác, camera khác).

## 6. Kết luận trong phạm vi đã đo

- Với tập dữ liệu, cấu hình và ngân sách huấn luyện này, **YOLOv8s và RT-DETR-L đạt mAP tương đương trên tập kiểm thử**, và RT-DETR-L cho mAP50–95 cao hơn trên bộ ngoài. YOLOv8s nhanh hơn khoảng 3 lần và nhỏ hơn khoảng 3 lần.
- Lỗi bỏ sót của YOLOv8s tập trung ở vật thể nhỏ và ảnh đông.
- **Không kết luận được:** mô hình nào vượt trội về độ chính xác (chênh lệch trong vùng nhiễu), ảnh hưởng của learning rate khởi động lên YOLOv8s, hành vi khi huấn luyện lâu hơn, báo động giả trên cảnh vắng capybara, hay tính tổng quát sang video hoặc miền khác.
- Hướng phát triển: video và đếm đàn, thêm ảnh nền, tập kiểm thử gán nhãn lại độc lập, nhiều seed và huấn luyện lâu hơn, đối chứng `warmup_bias_lr` cho YOLOv8s, xuất ONNX.

## 7. Việc còn thiếu

1. BDGB sinh lại ảnh đúng/sai và `ranked_samples` cho RT-DETR-L đã sửa.
2. Đo tốc độ xen kẽ YOLOv8s và RT-DETR-L đã sửa trong cùng một phiên.
3. (Tùy chọn) ba lượt YOLOv8s với `warmup_bias_lr` = 1e-4 để đối chứng.
4. Demo (BDGB, hạn 14/12) và thí nghiệm bổ sung cho mục 4.4.
