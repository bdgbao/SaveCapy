# Kết quả thực nghiệm và phân tích

[Lượt 2](../experiment/repeat/RESULTS.md) là kết quả chính. Mốc đối chứng lượt 1 dùng [YOLOv8s](../experiment/comparison.csv) và [RT-DETR-L sau điều chỉnh warmup](../experiment/RT-DETR/corrected/metrics.csv). Hai lượt dùng nhãn FCU gốc tại `b745b53` và Ultralytics 8.4.226.

Nhóm đối chiếu 18 dòng chỉ số, 518 lỗi theo khung và 1.200 mẫu thời gian. Sáu checkpoint có mã SHA-256 trong [metrics.csv](../experiment/repeat/metrics.csv). [Bảng đối chiếu ảnh 16](../experiment/repeat/label16_comparison.csv) lưu riêng số liệu trước và sau sửa.

Hai mô hình được tinh chỉnh tuần tự trong cùng phiên ở lượt 2. Nhóm đo tốc độ bằng cách xoay thứ tự các cấu hình. Lượt 1 dùng để xem kết quả thay đổi thế nào khi lặp lại thực nghiệm.

## 1. Thiết lập so sánh

- Cùng dữ liệu: 3 mức huấn luyện lồng nhau (778 / 1.556 / 3.111 ảnh), cùng 134 ảnh validation, 134 ảnh test (265 box) và 912 ảnh ngoài (1.061 box); test không dùng để chỉnh mô hình.
- Cố định 10 epoch, ảnh 256, batch 8, AdamW, lr0 = 0,0001, 1 epoch warmup, seed 42, FP32 và `deterministic=false`. Mỗi mức tinh chỉnh từ trọng số COCO.
- RT-DETR-L dùng `warmup_bias_lr=0.0001` sau thử nghiệm đối chứng ở 25% và 50%. YOLOv8s giữ 0,1. Hai mô hình khác nhau về cách đổi kích thước ảnh và sử dụng padding (báo cáo §4.1).
- Precision và Recall: ngưỡng confidence chọn để F1 cao nhất trên validation rồi giữ nguyên cho test và bộ ngoài; ghép một–một theo confidence, IoU ≥ 0,5. mAP tính bằng Ultralytics (conf 0,001, NMS IoU 0,7 cho YOLOv8s).
- Ngưỡng của hai mô hình **không so sánh trực tiếp được** vì thang điểm khác nhau; ngưỡng còn thay đổi theo lượt chạy (YOLOv8s ở 100%: 0,426 ở lượt 1, 0,603 ở lượt 2).

### Cấu hình và quá trình huấn luyện

Cả sáu tệp args.yaml của lượt 2 ghi nhận cùng các giá trị dưới đây. Các biến thể phơi sáng đã có trong FCU trước khi huấn luyện. Phép tăng cường trực tuyến chỉ dùng cho tập train.

| Nhóm | Cấu hình |
|---|---|
| AdamW | β₁ = 0,937, β₂ = 0,999, weight decay = 0,0005 |
| LR schedule | 1 epoch warmup, sau đó áp dụng linear decay |
| Tốc độ học ban đầu | `lr0=0.0001` |
| Final LR factor | `lrf=0.01` (1% tốc độ học ban đầu) |
| Batch size | 8 ảnh, nominal batch size 64 ảnh (`nbs=64`) |
| Deterministic training | `deterministic=false`, seed 42 |
| Tích lũy gradient | Tăng từ 1 đến 8 batch trong epoch warmup |
| Mosaic | `mosaic=1.0`, `close_mosaic=0` (bật cả 10 epoch) |
| Biến đổi hình học | `fliplr=0.5`, `scale=0.5`, `translate=0.1` |
| Màu sắc HSV | `hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4` |
| Disabled augmentations | Vertical flip, rotation, MixUp, CutMix, Copy-Paste |

Ba mức 25%, 50%, 100% tương ứng 98, 195, 389 batch mỗi epoch hay 980, 1.950, 3.890 batch sau 10 epoch. Tích lũy gradient khiến số bước cập nhật nhỏ hơn số batch. Cả hai đều tăng khi tăng dữ liệu.

![mAP trên tập validation qua 10 epoch](../experiment/repeat/validation.png)

Vòng tròn đánh dấu cực đại của từng đường trên [nhật ký huấn luyện](../experiment/repeat/train_times.csv). Fitness chọn best.pt bằng mAP50–95 validation. F1 được tính riêng sau khi chọn checkpoint và tối ưu ngưỡng trên validation. Chỉ số validation khi chạy lại val() với batch 1 trong metrics.csv có thể khác nhẹ so với nhật ký từng epoch.

| Mô hình | Train | Epoch tốt nhất | mAP50–95 cao nhất | F1 validation |
|---|---:|---:|---:|---:|
| YOLOv8s | 25% | 10 | 0,48438 | 0,760 |
| YOLOv8s | 50% | 6 | 0,47070 | 0,778 |
| YOLOv8s | 100% | 10 | 0,49771 | 0,766 |
| RT-DETR-L | 25% | 6 | 0,48639 | 0,783 |
| RT-DETR-L | 50% | 8 | 0,48141 | 0,779 |
| RT-DETR-L | 100% | 10 | 0,50145 | 0,807 |

Ở 100%, cả hai cực đại đều ở epoch cuối. Chưa đủ dữ liệu để kết luận mô hình đã hội tụ.

## 2. Kết quả (lượt 2)

Khoảng tin cậy 95% (Wilson) tính theo số box, coi các box độc lập. Các box cùng ảnh có tương quan, nên khoảng thực tế rộng hơn; dùng chúng để thấy cỡ nhiễu, không phải suy luận thống kê chặt.

### 2.1 Tập kiểm thử (134 ảnh, 265 box)

| Mô hình | Train | Ngưỡng | TP | FP | FN | Precision [95% CI] | Recall [95% CI] | F1 | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| YOLOv8s | 25% | 0,351 | 209 | 51 | 56 | 0,804 [0,751; 0,848] | 0,789 [0,736; 0,834] | 0,796 | 0,824 | 0,482 |
| YOLOv8s | 50% | 0,456 | 199 | 20 | 66 | 0,909 [0,863; 0,940] | 0,751 [0,696; 0,799] | 0,822 | 0,827 | 0,492 |
| YOLOv8s | 100% | 0,603 | 194 | 19 | 71 | 0,911 [0,865; 0,942] | 0,732 [0,676; 0,782] | 0,812 | 0,859 | 0,527 |
| RT-DETR-L | 25% | 0,574 | 219 | 39 | 46 | 0,849 [0,800; 0,887] | 0,826 [0,776; 0,867] | 0,837 | 0,852 | 0,488 |
| RT-DETR-L | 50% | 0,659 | 217 | 28 | 48 | 0,886 [0,840; 0,920] | 0,819 [0,768; 0,861] | 0,851 | 0,862 | 0,514 |
| RT-DETR-L | 100% | 0,632 | 224 | 33 | 41 | 0,872 [0,825; 0,907] | 0,845 [0,797; 0,884] | 0,858 | 0,866 | 0,528 |

### 2.2 Bộ ngoài Hydrochoerus (912 ảnh, 1.061 box)

| Mô hình | Train | Ngưỡng | TP | FP | FN | Precision [95% CI] | Recall [95% CI] | F1 | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| YOLOv8s | 25% | 0,351 | 993 | 174 | 68 | 0,851 [0,829; 0,870] | 0,936 [0,920; 0,949] | 0,891 | 0,937 | 0,671 |
| YOLOv8s | 50% | 0,456 | 1007 | 134 | 54 | 0,883 [0,863; 0,900] | 0,949 [0,934; 0,961] | 0,915 | 0,953 | 0,696 |
| YOLOv8s | 100% | 0,603 | 983 | 94 | 78 | 0,913 [0,894; 0,928] | 0,926 [0,909; 0,941] | 0,920 | 0,953 | 0,726 |
| RT-DETR-L | 25% | 0,574 | 992 | 203 | 69 | 0,830 [0,808; 0,850] | 0,935 [0,919; 0,948] | 0,879 | 0,933 | 0,732 |
| RT-DETR-L | 50% | 0,659 | 1023 | 166 | 38 | 0,860 [0,840; 0,879] | 0,964 [0,951; 0,974] | 0,909 | 0,952 | 0,751 |
| RT-DETR-L | 100% | 0,632 | 1023 | 168 | 38 | 0,859 [0,838; 0,878] | 0,964 [0,951; 0,974] | 0,909 | 0,948 | 0,751 |

mAP được tính từ đường cong Precision–Recall với ngưỡng confidence ban đầu 0,001. Ngưỡng chọn trên validation áp dụng cho P, R, F1 và phân tích lỗi. F1 = 2TP / (2TP + FP + FN).

### 2.3 Nhận xét có căn cứ

1. **Trên FCU ở mức 100%, mAP của hai mô hình gần nhau.** YOLOv8s và RT-DETR-L đạt mAP50 lần lượt 0,859 và 0,866, mAP50–95 là 0,527 và 0,528. Ở 25% và 50%, RT-DETR-L dẫn 0,028 và 0,035 về mAP50 ở lượt 2. Mức chênh thay đổi giữa hai lượt. Tại ngưỡng riêng, RT-DETR-L đạt Recall cao hơn ở cả ba mức và Precision cao hơn ở mức 25%.
2. **Trên bộ ngoài, RT-DETR-L đạt mAP50–95 cao hơn ở cả ba mức trong cả hai lượt.** Lượt 2 đạt 0,732 / 0,751 / 0,751 so với 0,671 / 0,696 / 0,726. Chênh lệch 0,025–0,061 lớn hơn dao động tối đa 0,016 giữa hai lượt của từng mô hình. Trung vị diện tích khung là 19,9% trên bộ ngoài và 15,4% trên FCU test. Nhóm chưa tách riêng ảnh hưởng của kích thước khung.
3. **F1 đổi thứ hạng giữa hai tập.** Tại ngưỡng riêng của từng checkpoint ở lượt 2, RT-DETR-L có F1 cao hơn trên FCU, YOLOv8s cao hơn trên Hydrochoerus ở cả ba mức. Ở 100% trên bộ ngoài, YOLOv8s có ít hơn 74 FP và nhiều hơn 40 FN. F1 đo tại một ngưỡng. mAP50–95 tổng hợp đường Precision–Recall ở nhiều ngưỡng IoU.
4. **Lượng dữ liệu và ngân sách tính toán cùng thay đổi.** Từ 25% lên 100%, mAP50 test của YOLOv8s tăng 0,824 lên 0,859 (lượt 1: 0,806 lên 0,862); RT-DETR-L tăng 0,852 lên 0,866 (lượt 1: 0,861 lên 0,864). mAP50–95 tăng ở cả hai (khoảng 0,046 ở YOLOv8s, 0,040 ở RT-DETR-L). Mức 50% và 100% có thêm 470 ảnh trạm bẫy ảnh mà 25% không có, nên so 25% với 50% còn lẫn thay đổi thành phần cảnh; test không chứa ảnh trạm bẫy ảnh nên lợi ích trực tiếp của nhóm này lên test không đo được.

## 3. Độ dao động giữa hai lần chạy cùng cấu hình

Mỗi lượt tinh chỉnh lại từ cùng trọng số COCO với seed 42 và `deterministic=false`.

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
- Ở mức 50%, khoảng cách mAP50 giữa hai mô hình tăng từ 0,004 lên 0,035. Hai lượt chưa đủ để kết luận về ý nghĩa thống kê của các chênh lệch.
- Đây chỉ là hai lần chạy mỗi cấu hình; không đủ để ước lượng độ lệch chuẩn chắc chắn.

## 4. Chất lượng và chi phí

- **Tốc độ lượt 2.** Trên RTX 5050 Laptop, 40 ảnh × 5 lượt × 6 checkpoint cho 1.200 mẫu. Gộp ba mức, trung vị suy luận YOLOv8s và RT-DETR-L là 6,0 và 20,8 ms (3,5 lần). Toàn bộ lệnh predict mất 7,6 và 21,8 ms (2,9 lần). Trung vị hậu xử lý là 0,94 và 0,34 ms.
- **Thời gian huấn luyện (10 epoch, lượt 2).** Ở 100% dữ liệu: YOLOv8s 235 s, RT-DETR-L 1.304 s, khoảng 5,6 lần; ở 25%: 59 s và 353 s.
- **Kích thước sau tinh chỉnh.** Hai checkpoint một lớp ở mức 100% có 11.135.987 và 32.808.131 tham số. GFLOPs ước tính ở 640 × 640 lần lượt là 28,64 và 109,89. Khi đo thời gian, nhóm dùng `imgsz=256`.
- **Giới hạn của số đo tốc độ:** GPU laptop; số ms tuyệt đối chỉ có nghĩa trong phiên đo (lượt 1 ở phiên khác từng cho số lớn hơn nhiều, nên không so ms giữa các phiên). Chỉ dùng tỉ lệ trong cùng một phiên.
- **Đánh đổi.** Ở 100% trên FCU, RT-DETR-L có nhiều hơn 30 TP và 14 FP. [Đối chiếu từng nhãn theo ảnh và chỉ số khung](../experiment/repeat/paired_detections.csv) cho thấy 190 khung cả hai cùng phát hiện đúng, 34 chỉ RT-DETR-L phát hiện đúng, 4 chỉ YOLOv8s phát hiện đúng và 37 cả hai cùng bỏ sót. YOLOv8s suy luận nhanh hơn khoảng 3,5 lần trong phiên đo gộp ba mức.

## 5. Phân tích lỗi

### 5.1 Phân tích định lượng theo từng box (lượt 2, cả hai mô hình)

Nguồn: `experiment/repeat/capybara_box_errors.csv` do BDGB xuất (commit `25ebf8a`, script `export_repeat_errors.py`), 134 ảnh test, 265 bounding box chuẩn. Mỗi dòng là một dự đoán thừa (FP) hoặc một bounding box chuẩn bị bỏ sót (FN) của một cấu hình. Số FP và FN của cả sáu cấu hình **khớp với `metrics.csv`**, nên file này nhất quán với bảng mục 2.1. Ngưỡng confidence là ngưỡng F1-max chọn trên validation (cột `threshold`), không phải 0,25 như ảnh đúng/sai ở 5.2; đối chiếu TP/FP/FN dùng IoU ≥ 0,5. TP = 265 − FN.

| Mô hình | Train | FP | FN | Ảnh có lỗi (trên 134) |
|---|---:|---:|---:|---:|
| YOLOv8s | 25% | 51 | 56 | 49 |
| YOLOv8s | 50% | 20 | 66 | 45 |
| YOLOv8s | 100% | 19 | 71 | 43 |
| RT-DETR-L | 25% | 39 | 46 | 40 |
| RT-DETR-L | 50% | 28 | 48 | 41 |
| RT-DETR-L | 100% | 33 | 41 | 34 |

[Sáu ảnh chứa 20 khung nhỏ](../experiment/repeat/small_boxes_100.csv) có tổng cộng 28 khung. Trong đó, 17/20 khung nhỏ tập trung ở ảnh 212, 304 và 321. Riêng ảnh 212 chiếm 45%. Không thể tách ảnh hưởng của mật độ khỏi kích thước chỉ bằng các tỉ lệ gộp.

| Ảnh | Tổng khung | Khung dưới 2% | FN nhỏ YOLOv8s 100% | FN nhỏ RT-DETR-L 100% |
|---|---:|---:|---:|---:|
| 180 | 3 | 1 | 0 | 0 |
| 212 | 9 | 9 | 9 | 5 |
| 243 | 2 | 1 | 1 | 0 |
| 304 | 6 | 5 | 5 | 5 |
| 321 | 7 | 3 | 3 | 3 |
| 508 | 1 | 1 | 1 | 0 |

**Bỏ sót theo diện tích bounding box chuẩn** (số box bị sót; tổng số box trong ngoặc):

| Diện tích bounding box chuẩn | Box | YOLOv8s 25/50/100% | RT-DETR-L 25/50/100% |
|---|---:|---:|---:|
| Dưới 2% diện tích ảnh | 20 | 18 / 18 / 19 | 14 / 13 / 13 |
| 2% đến 10% | 80 | 28 / 31 / 36 | 24 / 26 / 18 |
| 10% đến 30% | 88 | 10 / 14 / 14 | 7 / 8 / 10 |
| Từ 30% | 77 | 0 / 3 / 2 | 1 / 1 / 0 |

**Bỏ sót theo số capybara trong ảnh:**

| Số bounding box chuẩn trong ảnh | Box | YOLOv8s 25/50/100% | RT-DETR-L 25/50/100% |
|---|---:|---:|---:|
| 1 | 75 | 3 / 5 / 5 | 2 / 4 / 1 |
| 2–3 | 102 | 21 / 20 / 25 | 14 / 16 / 15 |
| 4 trở lên | 88 | 32 / 41 / 41 | 30 / 28 / 25 |

**Loại lỗi** theo IoU lớn nhất với phía đối diện (dưới 0,1 / từ 0,1 đến dưới 0,5 / từ 0,5 trở lên):

| Cấu hình | FN < 0,1 | FN [0,1 đến 0,5) | FN ≥ 0,5 | FP < 0,1 | FP [0,1 đến 0,5) | FP ≥ 0,5 |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8s 25% | 27 | 26 | 3 | 21 | 26 | 4 |
| YOLOv8s 50% | 40 | 24 | 2 | 10 | 8 | 2 |
| YOLOv8s 100% | 43 | 26 | 2 | 7 | 11 | 1 |
| RT-DETR-L 25% | 17 | 26 | 3 | 19 | 19 | 1 |
| RT-DETR-L 50% | 18 | 27 | 3 | 10 | 17 | 1 |
| RT-DETR-L 100% | 9 | 30 | 2 | 10 | 22 | 1 |

- **Cả hai mô hình bỏ sót chủ yếu box nhỏ.** Ở 100%, box dưới 2% diện tích bị sót 19/20 (YOLOv8s) và 13/20 (RT-DETR-L); box từ 30% gần như không bị sót (2/77 và 0/77).
- **Cả hai mô hình bỏ sót nhiều hơn ở ảnh đông.** Ở 100%, ảnh từ 4 capybara bị sót 41/88 (47%) với YOLOv8s và 25/88 (28%) với RT-DETR-L; ảnh một capybara chỉ 5/75 và 1/75. Kích thước và mật độ chồng lên nhau (đàn đông thường có box nhỏ hơn), nên chưa tách được ảnh hưởng riêng.
- **Khác biệt giữa hai mô hình.** Ở mức 100%, 43/71 FN của YOLOv8s có IoU tối đa dưới 0,1. Với RT-DETR-L, 30/41 FN có IoU tối đa từ 0,1 đến dưới 0,5, gợi ý sai lệch định vị. Trong 18 ảnh có ít nhất bốn con, YOLOv8s đếm thiếu trên 13 ảnh và thừa trên 1 ảnh. RT-DETR-L đếm thiếu trên 9 ảnh và thừa trên 4 ảnh.
- **FP thay đổi theo mức dữ liệu.** RT-DETR-L có ít FP hơn ở 25% (39 so với 51) và nhiều hơn ở 50% và 100% (28 so với 20 và 33 so với 19). Ở 100%, ảnh 321 có 6 FP của RT-DETR-L. Trong 33 FP của mô hình, 22 có IoU tối đa từ 0,1 đến dưới 0,5.
- **Lưu ý khi so FN/FP giữa hai mô hình:** mỗi mô hình có ngưỡng F1-max riêng, và đổi ngưỡng làm FN và FP đổi chiều ngược nhau, nên số FN/FP là kết quả của cặp (mô hình, ngưỡng), không phải của riêng kiến trúc. Chỉ một lượt chạy cho mỗi cấu hình, và dao động giữa hai lượt (mục 3) chưa được áp dụng cho các số đếm này.
- Cả sáu cấu hình cùng bỏ sót ít nhất một cá thể trên 15 ảnh và cùng có FP hoặc FN trên 19 ảnh. Nhóm giữ đủ 134 ảnh. Sau khi sửa ảnh 16, YOLOv8s 100% và RT-DETR-L 50%, 100% đều tăng một TP, giảm một FP và một FN. Ba cấu hình khác giữ nguyên. Báo cáo §4.7 chỉ chấm lại P/R tại ngưỡng đã khóa, chưa tính lại mAP.

### 5.2 Quan sát định tính trên ảnh đúng/sai (lượt 2, 100% dữ liệu)

Nguồn: `repeat/YOLOv8_100.jpg`, `repeat/RT-DETR_100.jpg` (5 ảnh tốt nhất và 5 ảnh kém nhất theo F1, confidence 0,25), và các ảnh so sánh `gt_*.png` / `prediction_*.png` do BDGB gửi cho ảnh 16, 258, 632. **Đây là quan sát trên một số ảnh chọn theo mức tốt/kém, không đại diện cho toàn bộ test.**

- **Ảnh tốt:** cả hai mô hình khớp rất sát (IoU 0,96–0,98) trên ảnh chỉ có một capybara lớn, rõ nét, bất kể màu hay ảnh xám.
- **Ảnh kém chung của cả hai mô hình:** ảnh 321 (nhiều capybara nhỏ ở xa trên mặt nước, ảnh xám) bị sót 7/7 ở cả hai mô hình; YOLOv8s không giữ lại dự đoán nào ở ngưỡng đã chọn, còn RT-DETR-L có 6 FP lệch vị trí (IoU lớn nhất 0,43). Ảnh 304 (nhóm nhỏ trong nước): cả hai bỏ sót gần hết (YOLOv8s 6, RT-DETR-L 5 box). Phù hợp với kết quả định lượng: vật nhỏ và đàn đông là điểm yếu.
- **Ảnh 16 và 632.** Ở mức 100%, IoU trên ảnh 16 tăng từ 0,498 lên 0,827 với YOLOv8s và từ 0,425 lên 0,722 với RT-DETR-L sau khi mở rộng nhãn. Ảnh 632 giữ nguyên nhãn. Khung YOLOv8s bao cả bóng phản chiếu nên IoU chỉ đạt 0,491.
- **Ảnh 258 (nghi lật gương trước đây) không có dấu hiệu lật.** Ảnh có 4 capybara, trong đó 3 con nhỏ che nhau. YOLOv8s ở 50% bỏ sót 2 con, cả hai mô hình ở 100% bỏ sót 1 con nhỏ trong nhóm che khuất (IoU lớn nhất với dự đoán 0,14 và 0,10). Đây là lỗi do che khuất và mật độ.
- **Ảnh 539 và 567.** Ở confidence 0,25, RT-DETR-L 100% có 5 và 8 FP. Ở ngưỡng chọn trên validation, ảnh 539 có 2 FP với RT-DETR-L và 1 FP với YOLOv8s. Cả hai đều không có lỗi trên ảnh 567. Chưa đủ bằng chứng để so sánh khả năng phân biệt các loài.

## 6. Hạn chế

- **Mẫu nhỏ, hai lượt cùng seed.** Với 134 ảnh test, mức dao động quan sát được chưa xác lập ngưỡng ý nghĩa thống kê.
- **Thời gian huấn luyện ngắn** (10 epoch). Kết quả áp dụng cho cấu hình và ngân sách này.
- **Cấu hình không đối xứng:** chỉ `warmup_bias_lr` của RT-DETR-L được sửa; chưa đối chứng YOLOv8s (xem mục 1). Có thể chạy thêm nếu còn thời gian GPU.
- **Tốc độ chỉ có nghĩa tương đối** vì GPU laptop; chỉ dùng tỉ lệ đo cùng phiên.
- **Ảnh không chứa capybara.** Tập kiểm thử và tập ngoài chỉ gồm ảnh có capybara nên chưa thể đánh giá tỉ lệ báo động giả trên cảnh vắng capybara.
- **Nhãn chưa được gán lại độc lập;** phạm vi khung không nhất quán ở một số ảnh (thân sau ở ảnh 16, bóng phản chiếu ở ảnh 632; mục 5.2), chưa có rà soát toàn bộ.
- **Thành phần cảnh thay đổi giữa các mức dữ liệu** (470 ảnh trạm bẫy ảnh chỉ có từ 50%).
- **Chưa đối chứng tính tổng quát giữa các nguồn dữ liệu ngoài một bộ ngoài;** không kết luận về miền khác (video, loài khác, camera khác).
- **Phân tích lỗi dựa trên một lượt chạy:** số FN/FP theo box chỉ có cho lượt 2, ở ngưỡng F1-max riêng của từng mô hình; chưa có độ dao động giữa các lần chạy cho các số đếm này, và chưa tách được ảnh hưởng của kích thước box khỏi mật độ.

## 7. Kết luận trong phạm vi đã đo

- Ở mức 100%, hai mô hình có mAP gần nhau trên FCU. RT-DETR-L có mAP50–95 cao hơn trên bộ ngoài ở cả ba mức trong cả hai lượt. YOLOv8s suy luận nhanh hơn khoảng 3,5 lần khi gộp ba mức và huấn luyện nhanh hơn khoảng 5,6 lần ở mức 100%.
- Cả hai bỏ sót nhiều ở nhóm khung nhỏ và ảnh đông. RT-DETR-L có ít FN hơn ở cả ba mức trong lượt 2. Các khoảng IoU mô tả mức chồng lấp, chưa xác định nguyên nhân từng lỗi.
- Hai lượt cùng seed chưa đủ để xác định mô hình có ưu thế ổn định trên FCU. Nhóm chưa đánh giá thời lượng huấn luyện dài hơn, báo động giả trên cảnh trống hoặc khả năng chuyển sang video và các loài khác.
- Hướng phát triển: video và đếm đàn, thêm ảnh không chứa capybara, tập kiểm thử gán nhãn lại độc lập, nhiều seed và huấn luyện lâu hơn, đối chứng `warmup_bias_lr` cho YOLOv8s, xuất ONNX.

## 8. Bàn giao và tái lập

Đặt nguyên `SaveCapy-checkpoints.zip` trong `demo/`. Chạy `experiment/.venv/Scripts/python.exe demo/install_checkpoints.py` tại gốc. Trình cài kiểm tra SHA-256 và chỉ lấy sáu trọng số. Tránh giải nén cả gói vì các gói cũ có thể chứa README và mã demo phiên bản trước.

Xem báo cáo §4.8, [cài đặt demo](../demo/README.md) và [hướng dẫn tái lập](../experiment/README.md).
