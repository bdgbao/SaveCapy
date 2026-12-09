# Phát hiện capybara trong ảnh

## 1. Lý do chọn đề tài

Bẫy ảnh (camera trap) giúp thu thập dữ liệu về động vật hoang dã với chi phí thấp và ít gây xáo trộn, nhưng việc trích xuất thông tin từ ảnh theo cách truyền thống do con người thực hiện nên rất tốn thời gian. Norouzzadeh và cộng sự [1] cho thấy học sâu có thể tự động hóa phần lớn công việc này trên bộ Snapshot Serengeti (48 loài).

Đề tài áp dụng hướng đó cho một loài: capybara (*Hydrochoerus hydrochaeris*). Một mô hình phát hiện cho biết ảnh có capybara hay không, ở đâu và có bao nhiêu cá thể nhìn thấy được. Đây là bước đầu để lọc ảnh và đếm cá thể trên từng ảnh.

Các ứng dụng phụ:
- **An toàn giao thông.** Trên một đoạn cao tốc phía tây bang São Paulo (Brazil), 946 capybara liên quan đến tai nạn trong giai đoạn 2019–2020, trong đó 323 con chết [2].
- **Y tế công cộng.** Tại đông nam Brazil, capybara là vật chủ chính của ve *Amblyomma sculptum*, loài ve chủ yếu truyền bệnh sốt đốm Brazil sang người [3].

Về mặt thị giác máy tính, bài toán có các khó khăn dự kiến: che khuất bởi cỏ và nước, nhiều cá thể chồng lấn, con non có kích thước nhỏ, dễ nhầm với loài có ngoại hình gần giống, và thay đổi miền ảnh (vườn thú, tự nhiên, ban đêm).

## 2. Phát biểu bài toán

**Đầu vào:** một ảnh tĩnh màu

$$
I \in \mathbb{R}^{H \times W \times 3}
$$

**Đầu ra:** một tập dự đoán, có thể rỗng

$$
\hat{Y} = \{(\hat{b}_i, \hat{s}_i)\}_{i=1}^{N}, \qquad \hat{b}_i = (x_1, y_1, x_2, y_2), \qquad \hat{s}_i \in [0, 1]
$$

Trong đó mỗi box bao một cá thể capybara, và điểm số là độ tin cậy của dự đoán. Chỉ có một lớp (capybara).

**Học có giám sát:** cho tập huấn luyện gồm các ảnh kèm box thật

$$
\mathcal{D} = \{(I_k, Y_k)\}_{k=1}^{K}
$$

cần học hàm dự đoán

$$
f_\theta : I \mapsto \hat{Y}
$$

**Dự đoán đúng:** một box dự đoán khớp với một box thật chưa được ghép khi

$$
\mathrm{IoU}(\hat{b}, b) = \frac{|\hat{b} \cap b|}{|\hat{b} \cup b|} \ge \tau
$$

Các dự đoán được ghép theo thứ tự độ tin cậy giảm dần, mỗi box thật chỉ được ghép một lần. Dự đoán không ghép được là false positive; box thật không được ghép là false negative.

**Đánh giá:** Precision, Recall, mAP@0.5, mAP@0.5:0.95 và tốc độ suy luận, so sánh giữa YOLOv8s và RT-DETR-L.

## 3. Phạm vi
- Ảnh tĩnh, một lớp.
- Không gồm video, tracking, đếm quần thể, triển khai thiết bị biên, phân loại nhiều loài, baseline zero-shot.
- Bẫy ảnh là ứng dụng hướng tới. Chất lượng trên ảnh bẫy thật hoặc ảnh hồng ngoại chỉ được kết luận nếu tập đánh giá có loại ảnh này.

## 4. Hình minh họa
![Đầu vào và đầu ra của bài toán](figures/input_output.svg)

*Hình 1. Sơ đồ tự vẽ.*

![Đầu vào và đầu ra trên ảnh thật](figures/input_output_real.png)

*Hình 2. Hai ảnh thật từ tập test: đàn thưa có con non bị che một phần (hàng trên) và đàn dày đặc, che khuất nhiều, ảnh xám (hàng dưới). Khung đỏ là nhãn chuẩn của tập dữ liệu, dùng để minh họa đầu ra, không phải dự đoán của mô hình. Nguồn: FCU Capybara v1, Roboflow Universe (fcu-4rtty/capybara-laaqx), giấy phép CC BY 4.0. Lưu ý: giấy phép CC BY là của bản xuất dữ liệu trên Roboflow; bản quyền các ảnh gốc phía sau chưa được kiểm chứng. Ảnh đã bị kéo giãn về 256×256.*

## Tài liệu tham khảo
1. M. S. Norouzzadeh et al., "Automatically identifying, counting, and describing wild animals in camera-trap images with deep learning," *PNAS* 115(25), 2018. https://doi.org/10.1073/pnas.1719367115
2. G. C. F. Ramos, M. J. Araújo, M. Marinho, "Road ecology impact on capybara species...," *Arq. Bras. Med. Vet. Zootec.* 77(2), 2025. https://doi.org/10.1590/1678-4162-13312
3. H. R. Luz et al., "Epidemiology of capybara-associated Brazilian spotted fever," *PLoS Negl. Trop. Dis.* 13(9): e0007734, 2019. https://doi.org/10.1371/journal.pntd.0007734
