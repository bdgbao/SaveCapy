# Phương pháp: YOLOv8s và RT-DETR-L

Chi tiết cài đặt đối chiếu với mã Ultralytics 8.4.226, đúng phiên bản BDGB đã chạy (tag `v8.4.226`, commit `af210dc`; báo cáo T001, 09/12/2026).

## 1. Tổng quan

| Hướng | Đại diện | Ý chính | Vai trò |
|---|---|---|---|
| Hai giai đoạn | Faster R-CNN [5] | Sinh vùng đề xuất, sau đó phân loại và tinh chỉnh box | Chỉ giới thiệu |
| Một giai đoạn | YOLOv8 [1] | Dự đoán dày đặc trên bản đồ đặc trưng, lọc bằng NMS | **Thực nghiệm** |
| Transformer | DETR [4], RT-DETR [2] | Dự đoán tập đối tượng bằng query, ghép cặp một–một | **Thực nghiệm (RT-DETR-L)** |
| Open-vocabulary | Grounding DINO [6], OWL-ViT [7] | Phát hiện theo mô tả văn bản | Chỉ giới thiệu |

**Lý do chọn:** hai mô hình thời gian thực đại diện cho hai cách thiết kế khác nhau (dự đoán dày đặc + NMS và dự đoán tập hợp bằng query).

## 2. YOLOv8s

### 2.1 Pipeline
```mermaid
flowchart LR
  A[Ảnh] --> B[Backbone: Conv, C2f, SPPF]
  B --> C[Neck: hợp nhất hai chiều P3, P4, P5]
  C --> D[Head tách rời: box và lớp]
  D --> E[Giải mã box]
  E --> F[Lọc ngưỡng + NMS]
```

**Đầu vào.** YOLOv8s nhận tensor RGB số thực theo thứ tự số ảnh, số kênh, chiều cao, chiều rộng. Giá trị pixel được chia cho 255 để đưa về [0, 1]. Với từng ảnh và `imgsz=256`, `predict()` đưa cạnh dài về 256 pixel, giữ tỉ lệ và thêm ít hàng hoặc cột nhất để hai chiều chia hết cho 32 (*minimum padding*).

| Ảnh gốc (cao × rộng) | Sau đổi kích thước | Padding | Tensor đầu vào |
|---|---|---|---|
| FCU 256 × 256 | 256 × 256 | Không | 1 × 3 × 256 × 256 |
| Hydrochoerus 375 × 500 | 192 × 256 | Không | 1 × 3 × 192 × 256 |
| Ví dụ 400 × 500 | 205 × 256 | 9 hàng trên, 10 hàng dưới | 1 × 3 × 224 × 256 |

### 2.2 Kiến trúc [1][8]
- **Backbone.** Các lớp Conv có stride 2 xen kẽ với khối C2f. Khối SPPF ở cuối backbone dùng ba phép max pooling liên tiếp với kernel 5 × 5, stride 1 và padding 2. Receptive field (RF) của các phép pooling lần lượt là 5 × 5, 9 × 9 và 13 × 13 trên bản đồ đặc trưng đầu vào của SPPF.
- **Neck.** Các tầng kết hợp đặc trưng từ trên xuống bằng upsampling và từ dưới lên bằng downsampling.
- **Head:** anchor-free, tách rời nhánh box và nhánh phân loại, dự đoán ở stride 8, 16, 32.
- **Bản s:** hệ số độ sâu 0,33; độ rộng 0,50.
- Box được biểu diễn bằng khoảng cách từ điểm tham chiếu đến bốn cạnh. Mỗi khoảng cách là kỳ vọng của một phân phối rời rạc (mặc định 16 bin):

$$
\hat{d} = \sum_{i=0}^{15} i \cdot P(i)
$$

### 2.3 Label assignment bằng Task-Aligned Assigner [9]
Với mỗi cặp (điểm dự đoán, bounding box chuẩn), $s$ là class score của lớp chuẩn, $u$ là CIoU (chặn dưới 0):

$$
t = s^{\alpha} \cdot u^{\beta}, \qquad \alpha = 0.5,\ \beta = 6.0
$$

Điểm ứng viên là điểm tham chiếu nằm trong bounding box chuẩn; khi chọn ứng viên, cạnh box nhỏ hơn 16 px (stride của P4, tính trên ảnh đầu vào) được nới thành 16 px quanh tâm. Lấy top-k theo $t$ với $k = 10$. Điểm được gán cho nhiều box thì giữ box có overlap lớn nhất. Nhãn mềm:

$$
\hat{t} = \frac{t}{\max t} \cdot \max u
$$

(hai giá trị max lấy theo từng bounding box chuẩn).

### 2.4 Hàm mất mát

$$
\mathcal{L} = \lambda_{box}\mathcal{L}_{box} + \lambda_{cls}\mathcal{L}_{cls} + \lambda_{dfl}\mathcal{L}_{dfl}, \qquad (\lambda_{box}, \lambda_{cls}, \lambda_{dfl}) = (7.5,\ 0.5,\ 1.5)
$$

Đặt $T = \max(\sum \hat{t}, 1)$.

**Phân loại** (BCE trên mọi điểm):

$$
\mathcal{L}_{cls} = \frac{1}{T}\sum \mathrm{BCE}(p, \hat{t})
$$

**Box** (CIoU [10], trên điểm dương):

$$
\mathcal{L}_{box} = \frac{1}{T}\sum_{j \in pos} \hat{t}_j \left(1 - \mathrm{CIoU}_j\right)
$$

$$
\mathrm{CIoU} = \mathrm{IoU} - \frac{\rho^2(\mathbf{c}, \mathbf{c}^{gt})}{D^2} - a v, \quad v = \frac{4}{\pi^2}\left(\arctan\frac{w^{gt}}{h^{gt}} - \arctan\frac{w}{h}\right)^2, \quad a = \frac{v}{1 - \mathrm{IoU} + v}
$$

$\rho$ là khoảng cách giữa hai tâm, $D$ là đường chéo của box nhỏ nhất bao cả hai.

**Distribution Focal Loss** [11]: khoảng cách từ điểm tham chiếu đến mỗi cạnh được tính theo đơn vị bước lưới. Với 16 bin, Ultralytics chặn mục tiêu $y$ trong $[0;14{,}99]$. Như vậy, $y_l=\lfloor y\rfloor$ và $y_l+1$ đều thuộc khoảng chỉ số từ 0 đến 15. Gọi $S_i$ là xác suất bin $i$.

$$
\mathrm{DFL} = -\left[(y_l + 1 - y)\log S_{y_l} + (y - y_l)\log S_{y_l+1}\right]
$$

DFL được lấy trung bình trên bốn cạnh, nhân trọng số $\hat{t}_j$ và chia $T$.

### 2.5 Đầu ra và hậu xử lý

Với một ảnh 256 × 256, tensor sau giải mã có dạng 1 × 5 × 1.344. Mỗi cột chứa tâm, chiều rộng, chiều cao theo pixel trên ảnh đã tiền xử lý và confidence. Sau lọc và NMS, thư viện bỏ phần padding nếu có, quy đổi về ảnh gốc và trả về `boxes.data` dạng N × 6. Mỗi hàng gồm (x1, y1, x2, y2, s, 0), trong đó s là confidence và 0 là mã lớp capybara.

Trong thực nghiệm lượt 2 và demo, nhóm đặt NMS IoU 0,70 cho YOLOv8s, confidence ban đầu 0,001 và tối đa 300 khung. Ứng dụng lọc tiếp theo ngưỡng F1 của từng checkpoint. Các ảnh xếp hạng minh họa dùng confidence 0,25.

## 3. RT-DETR-L

### 3.1 Pipeline
```mermaid
flowchart LR
  A[Ảnh] --> B[Backbone HGNetv2: S3, S4, S5]
  B --> C[Hybrid encoder: AIFI trên S5, CCFF hợp nhất đa tỉ lệ]
  C --> D[Chọn 300 query]
  D --> E[Transformer decoder 6 lớp]
  E --> F[Tập box và lớp, không NMS]
```

**Đầu vào.** RT-DETR-L nhận tensor RGB số thực B × 3 × 256 × 256 với `imgsz=256`. B là số ảnh trong batch. Thư viện chia giá trị pixel cho 255 để đưa về [0, 1]. Khi gọi `predict()` cho từng ảnh, ảnh FCU 256 × 256 và ảnh Hydrochoerus 375 × 500 đều cho tensor 1 × 3 × 256 × 256. Thư viện đổi kích thước trực tiếp, không dùng padding, nên ảnh chữ nhật thay đổi tỉ lệ.

**Đầu ra.** Mỗi ảnh có 300 ứng viên dạng (cx, cy, w, h, s, 0) với tọa độ và kích thước chuẩn hóa, confidence s và mã lớp 0. Thư viện lọc theo confidence, không dùng NMS. Kết quả `boxes.data` có N hàng dạng (x1, y1, x2, y2, s, 0) với tọa độ hai góc theo pixel trên ảnh gốc.

### 3.2 Kiến trúc [2]
- **Backbone:** HGNetv2 cho bản L (paper còn có bản ResNet).
- **AIFI.** Hybrid encoder chỉ áp dụng self-attention trên S5. Sau khi chiếu đặc trưng về 256 kênh và trải phẳng hai chiều không gian, Ultralytics cộng positional encoding hai chiều vào query và key. Trước phép chiếu riêng cho từng head, multi-head attention nhận các đầu vào sau

$$
X=\mathrm{Flatten}(\mathrm{Proj}(S_5)), \qquad Q=K=X+P_{\mathrm{pos}}, \qquad V=X.
$$

- **CCFF.** Đầu ra AIFI được đưa về dạng bản đồ đặc trưng $F_5$. CCFF hợp nhất $S_3$, $S_4$ và $F_5$ bằng các khối convolution (RepC3 trong cấu hình Ultralytics).

$$
O = \mathrm{CCFF}(\{S_3, S_4, F_5\})
$$

- **Chọn query:** lấy 300 đặc trưng encoder có class score cao nhất làm query ban đầu. Bài báo gốc đề xuất *uncertainty-minimal query selection* để đặc trưng được chọn tốt cả về phân loại lẫn định vị. Độ bất định là độ lệch giữa phân phối định vị $P$ và phân loại $C$:

$$
U(\hat{X}) = \lVert P(\hat{X}) - C(\hat{X}) \rVert
$$

- **Cách triển khai trong Ultralytics.** Mục tiêu phân loại cho cặp đã ghép là IoU, để class score phản ánh chất lượng định vị. Khi suy luận ở 256 × 256, mô hình xếp hạng 1.344 vị trí theo logit lớp capybara, lấy đặc trưng và khung tham chiếu của 300 vị trí đầu. Mô hình không tính trực tiếp $U$ khi xếp hạng.
- **Decoder:** 6 lớp, có auxiliary head, tinh chỉnh dần box. Có thể bớt số lớp khi suy luận để tăng tốc mà không huấn luyện lại.

### 3.3 Ghép cặp một–một (Hungarian)

$$
\hat{\sigma} = \arg\min_{\sigma} \sum_{i=1}^{M} \left[ 2\,C_{cls}(i, \sigma(i)) + 5\,\lVert b_i - \hat{b}_{\sigma(i)} \rVert_1 - 2\,\mathrm{GIoU}(b_i, \hat{b}_{\sigma(i)}) \right]
$$

$M$ là số bounding box chuẩn, $\sigma(i)$ là query ghép với box $i$; $C_{cls}$ là chi phí phân loại dạng focal. Query không được ghép là "không có đối tượng".

Với $p$ là xác suất của lớp chuẩn, đặt $\alpha_m=0{,}25$, $\gamma_m=2$, $\varepsilon=10^{-8}$. Ultralytics lấy chi phí dương trừ chi phí âm.

$$
C_{cls}=-\alpha_m(1-p)^{\gamma_m}\log(p+\varepsilon)
+(1-\alpha_m)p^{\gamma_m}\log(1-p+\varepsilon).
$$

Chi phí GIoU trong mã là $2(1-\mathrm{GIoU})$. Bỏ hằng số $2M$ trong tổng không đổi nghiệm ghép.

### 3.4 Hàm mất mát

$$
\mathcal{L} = 1 \cdot \mathcal{L}_{VFL} + 5 \cdot \mathcal{L}_{L1} + 2 \cdot \mathcal{L}_{GIoU}
$$

**Varifocal Loss** [12], với $p$ là xác suất dự đoán, $q$ là IoU giữa box dự đoán và box được ghép:

$$
\mathrm{VFL}(p, q) = \begin{cases} -q\,\left[q \log p + (1 - q)\log(1 - p)\right] & \text{query được ghép} \\ -\alpha\, p^{\gamma} \log(1 - p) & \text{không được ghép} \end{cases}
$$

**GIoU** [13], $E$ là box nhỏ nhất bao cả $A$ và $B$:

$$
\mathcal{L}_{GIoU} = 1 - \left(\mathrm{IoU} - \frac{|E \setminus (A \cup B)|}{|E|}\right)
$$

L1 và GIoU chỉ tính trên các cặp đã ghép và được chuẩn hóa theo số bounding box chuẩn. Hàm mất mát tổng thể còn gồm các thành phần tương ứng cho đầu ra encoder, các lớp decoder trung gian và nhánh denoising.

> Ultralytics 8.4.226 dùng α = 0,25 và γ = 1,5 cho VFL (`use_vfl=True`). Chi phí ghép Hungarian dùng γ = 2,0.

### 3.5 Denoising training

Mỗi nhóm query phụ xuất phát từ bản sao nhãn chuẩn. Các positive query học cách khôi phục khung ban đầu. Các negative query chịu nhiễu mạnh hơn và học cách nhận diện nền. Với một lớp, chọn lại ngẫu nhiên mã lớp vẫn cho mã 0. Attention mask cách ly các nhóm và ngăn query chính đọc các query phụ. Các cặp được biết trước cung cấp tín hiệu học bổ sung khi ghép Hungarian còn thay đổi. Nhánh này chỉ chạy khi huấn luyện.

## 4. Khác biệt chính

| Tiêu chí | YOLOv8s | RT-DETR-L |
|---|---|---|
| Kiểu dự đoán | Dày đặc trên 3 tỉ lệ | Tập 300 query |
| Đặc trưng | CNN | CNN + self-attention (S5) + Transformer decoder |
| Label assignment | One-to-many (TAL) | One-to-one (Hungarian) |
| Hàm mất mát phân loại | BCE | Varifocal |
| Hàm mất mát định vị | CIoU + DFL | L1 + GIoU |
| NMS | Có | Không |
| Tham số / FLOPs (640) | 11,2 M / 28,6 G [8] | 32 M / 110 G [3] |
| AP trên COCO | 44,9 [8] | 53,0 [3] |

**Lưu ý khi so sánh:**
- Hai mô hình khác cỡ (RT-DETR-L lớn hơn khoảng 3 lần về tham số), nên chênh lệch kết quả không thể quy riêng cho CNN hay Transformer.
- Số COCO ở trên không phải kết quả trên capybara. Tốc độ hai nguồn đo khác điều kiện nên không đưa vào bảng.

## Tài liệu tham khảo
1. G. Jocher, A. Chaurasia, J. Qiu, *Ultralytics YOLOv8*, phần mềm, 2023. https://github.com/ultralytics/ultralytics (không có paper chính thức)
2. Y. Zhao et al., "DETRs Beat YOLOs on Real-time Object Detection," CVPR 2024. https://arxiv.org/abs/2304.08069
3. Mã chính thức RT-DETR. https://github.com/lyuwenyu/RT-DETR
4. N. Carion et al., "End-to-End Object Detection with Transformers," ECCV 2020.
5. S. Ren et al., "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks," NeurIPS 2015.
6. S. Liu et al., "Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection," ECCV 2024.
7. M. Minderer et al., "Simple Open-Vocabulary Object Detection with Vision Transformers," ECCV 2022.
8. Tài liệu Ultralytics YOLOv8. https://docs.ultralytics.com/models/yolov8/
9. C. Feng et al., "TOOD: Task-aligned One-stage Object Detection," ICCV 2021.
10. Z. Zheng et al., "Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression," AAAI 2020.
11. X. Li et al., "Generalized Focal Loss," NeurIPS 2020.
12. H. Zhang et al., "VarifocalNet: An IoU-aware Dense Object Detector," CVPR 2021.
13. H. Rezatofighi et al., "Generalized Intersection over Union," CVPR 2019.

Mã đã đối chiếu: `ultralytics/utils/loss.py`, `utils/tal.py`, `models/utils/loss.py`, `nn/tasks.py`, `cfg/default.yaml`, `cfg/models/v8/yolov8.yaml`, `cfg/models/rt-detr/rtdetr-l.yaml`.
