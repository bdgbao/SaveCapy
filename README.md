# SaveCapy · Phát hiện capybara trong ảnh tĩnh

**CS231 – Nhập môn Thị giác máy tính** · Trường Đại học Công nghệ Thông tin, ĐHQG-HCM

**Giảng viên** · TS. Mai Tiến Dũng

| Thành viên | MSSV |
|---|---|
| Nguyễn Huy Hoàng | 24520556 |
| Bùi Diên Gia Bảo | 24520143 |

[Báo cáo PDF](reports/report/report.pdf) · [Slide PDF](reports/slides/slides.pdf) · [Bảng kết quả đầy đủ](experiment/repeat/RESULTS.md) · [Chạy demo](#demo)

## Giới thiệu đề tài

Nhóm so sánh YOLOv8s và RT-DETR-L để tìm từng cá thể capybara trong ảnh, đặc biệt khi các con đứng sát nhau hoặc chỉ chiếm một vùng nhỏ. Nhóm đánh giá tác động của lượng dữ liệu huấn luyện, khả năng tổng quát hóa sang nguồn ảnh khác và chi phí xử lý.

Trên FCU với toàn bộ dữ liệu train, **RT-DETR-L có nhiều hơn 30 TP và 14 FP** so với YOLOv8s ở lượt 2. Khi [đối chiếu cùng khung chuẩn](experiment/repeat/paired_detections.csv), 34 khung chỉ RT-DETR-L phát hiện đúng và 4 khung chỉ YOLOv8s phát hiện đúng. Hai mô hình có mAP50–95 gần nhau. YOLOv8s suy luận nhanh hơn khoảng 3,5 lần khi gộp ba mức train.

### Cấu trúc repository

```text
SaveCapy/
├── data/                         Hai bộ dữ liệu, ảnh demo và kết quả mẫu
│   ├── dataset_check/             Minh chứng kiểm tra cách chia dữ liệu ban đầu
│   └── protocol/                  Danh sách chia tập và YAML, seed 42
├── experiment/
│   ├── experiments/
│   │   ├── 01_fcu/               Kiểm thử trên FCU
│   │   ├── 02_external/          Đánh giá trên nguồn ảnh khác
│   │   └── 03_cost/              Chất lượng và chi phí tính toán
│   ├── beyond_analysis/
│   │   ├── 01_repeatability/     So sánh hai lượt chạy
│   │   └── 02_errors/            Phân tích lỗi theo từng khung
│   ├── pipeline/                  Mã huấn luyện, đánh giá và tổng hợp
│   ├── YOLOv8/                    Cấu hình và môi trường YOLOv8s
│   ├── RT-DETR/                   Cấu hình và đối chứng RT-DETR-L
│   ├── repeat/                    Kết quả chính thức, lượt 2
│   ├── recheck/                   Số liệu đối chứng lượt đầu
│   ├── ranked_samples/            Dữ liệu YOLOv8s dùng đối chiếu
│   └── make_figures.py            Bảy biểu đồ và hai bảng phân tích lỗi
├── reports/
│   ├── report/                    LaTeX, hình và PDF báo cáo
│   └── slides/                    Slide, mã LaTeX, hình, kịch bản và hỏi đáp
├── demo/                          Ứng dụng Tkinter và trình cài checkpoint
└── README.md
```

## Phương pháp thực hiện

- **YOLOv8s** dự đoán ở nhiều vị trí rồi dùng NMS để loại khung trùng.
- **RT-DETR-L** kết hợp CNN và Transformer, tinh chỉnh 300 truy vấn đối tượng và học cách ghép một–một bằng thuật toán Hungarian.

Cả hai được tinh chỉnh từ trọng số COCO ở ba mức dữ liệu lồng nhau. Mỗi cấu hình chạy hai lượt với seed 42. YOLOv8s dùng `warmup_bias_lr=0.1`, RT-DETR-L dùng `0.0001`. Mỗi cấu hình dùng ngưỡng confidence tối đa hóa F1 trên validation, sau đó giữ nguyên khi đánh giá trên cả hai bộ test. Precision và Recall dùng IoU ≥ 0,50. mAP50–95 đánh giá cả độ khít của khung.

Xem [báo cáo](reports/report/report.pdf) để đối chiếu kiến trúc hai mô hình (§2), quy trình đánh giá (§3.6) và tài liệu tham khảo. [Hướng dẫn thực nghiệm](experiment/README.md) trình bày cách tái lập các kết quả ở §4. [Tài liệu thuyết trình](reports/README.md) gồm kịch bản, câu hỏi phản biện và hướng dẫn biên dịch.

## Dataset sử dụng

| Nguồn trên Roboflow Universe, CC BY 4.0 | Vai trò | Số ảnh | Số khung |
|---|---|---:|---:|
| [FCU Capybara v1](https://universe.roboflow.com/fcu-4rtty/capybara-laaqx/dataset/1) | Train 25% / 50% / 100% | 778 / 1.556 / 3.111 | 1.405 / 3.129 / 6.140 |
| FCU Capybara | Validation | 134 | 256 |
| FCU Capybara | Test | 134 | 265 |
| [Hydrochoerus hydrochaeris v1](https://universe.roboflow.com/jardim-botnico-ufjf-rcgb8/hydrochoerus-hydrochaeris/dataset/1) | Chỉ đánh giá ngoài | 912 | 1.061 |

Các biến thể của cùng ảnh gốc được giữ chung tập. Dùng [danh sách seed 42](data/protocol/manifest.json) để xác định vai trò từng ảnh, kể cả khi tên thư mục lưu ảnh khác tên tập thực nghiệm. Xem [thống kê và xử lý nhãn](data/DATASET_SUMMARY.md).

## Experiments

Các biểu đồ chính dùng [kết quả lượt 2](experiment/repeat/metrics.csv). Các vòng chạy trước phục vụ đối chứng. Các bảng chính dùng nhãn gốc trước khi sửa ảnh 16. [Bảng 13](experiment/repeat/label16_comparison.csv) ghi riêng kết quả chấm lại cả sáu checkpoint ở ngưỡng cố định, chưa tính lại mAP.

Ở mức 100%, cả hai mô hình đạt mAP50–95 validation cao nhất ở epoch cuối. [Nhật ký 60 epoch](experiment/repeat/train_times.csv) chưa đủ để kết luận từng mô hình đã hội tụ. Cùng huấn luyện 10 epoch, ba mức dữ liệu cần 980, 1.950 và 3.890 batch. Thành phần cảnh và số bước cập nhật cũng thay đổi theo quy mô tập train.

![Quá trình huấn luyện ở ba mức dữ liệu](experiment/repeat/validation.png)

### 1. [Kiểm thử FCU](experiment/experiments/01_fcu/)

Ở mức 100%, mAP50–95 lần lượt là 0,527 và 0,528. YOLOv8s có Precision cao hơn (0,911 so với 0,872), còn RT-DETR-L có Recall cao hơn (0,845 so với 0,732). Ở ngưỡng tối ưu F1 trên validation của từng checkpoint, RT-DETR-L có F1 cao hơn ở cả ba mức trên FCU test, đạt 0,858 so với 0,812 ở mức 100%.

![mAP theo lượng dữ liệu huấn luyện trên FCU](experiment/experiments/01_fcu/fig_test.png)

### 2. [Đánh giá trên Hydrochoerus hydrochaeris](experiment/experiments/02_external/)

RT-DETR-L đạt mAP50–95 cao hơn ở cả ba mức. Khi dùng toàn bộ tập train, hai kết quả là 0,751 cho RT-DETR-L và 0,726 cho YOLOv8s. Giữ nguyên ngưỡng từ FCU validation, YOLOv8s lại có F1 cao hơn ở cả ba mức trong lượt 2, đạt 0,920 so với 0,909 ở mức 100%.

![mAP trên bộ ngoài](experiment/experiments/02_external/fig_external.png)

### 3. [Chất lượng và chi phí tính toán](experiment/experiments/03_cost/)

Trên RTX 5050 Laptop, trung vị suy luận là 6,0 và 20,8 ms/ảnh. Huấn luyện 10 epoch ở mức 100% mất 235 và 1.304 giây, theo thứ tự YOLOv8s và RT-DETR-L.

![Thời gian suy luận và toàn bộ lệnh predict](experiment/experiments/03_cost/fig_cost.png)

### Beyond analysis

| [Độ ổn định giữa hai lượt](experiment/beyond_analysis/01_repeatability/) | [Phân tích lỗi theo kích thước và mật độ](experiment/beyond_analysis/02_errors/) |
|---|---|
| ![Hai lượt huấn luyện](experiment/beyond_analysis/01_repeatability/fig_repeat.png) | ![Tỉ lệ bỏ sót theo nhóm](experiment/beyond_analysis/02_errors/fig_errors.png) |
| mAP50 trên FCU dao động tới 0,019 giữa hai lượt. Chênh lệch nhỏ cần được kiểm tra thêm. | Ở mức 100%, YOLOv8s bỏ sót 19/20 cá thể nhỏ và RT-DETR-L bỏ sót 13/20. [Sáu ảnh](experiment/repeat/small_boxes_100.csv) chứa toàn bộ 20 khung nhỏ, trong đó 17 khung thuộc ba ảnh đông cá thể. |

### Tái lập kết quả

Chạy PowerShell từ thư mục gốc. Để dựng lại bảy biểu đồ và hai bảng phân tích lỗi từ dữ liệu có sẵn, chỉ cần Python 3.12, NumPy và Matplotlib. Có thể dùng luôn môi trường demo bên dưới.

```powershell
py -3.12 -m venv experiment/.venv
experiment/.venv/Scripts/python.exe -m pip install numpy matplotlib
experiment/.venv/Scripts/python.exe experiment/make_figures.py
```

Để **huấn luyện lại**, làm theo [hướng dẫn thực nghiệm](experiment/README.md) trong bản sao riêng. Hướng dẫn bao gồm phiên bản nhãn ảnh #16, cài đặt CUDA, tải trọng số COCO, lệnh train, đánh giá và xuất lỗi. Chạy lại có thể thay đổi số liệu vì huấn luyện dùng cấu hình `deterministic=false`.

## Demo

Chọn một ảnh để xem cả sáu cấu hình. Hai hàng lần lượt là YOLOv8s và RT-DETR-L. Ba cột tương ứng 25%, 50% và 100% dữ liệu huấn luyện.

![Ví dụ lưới kết quả trên ảnh thử số 8](data/demo_results/grid_8_preview.png)

### Cài đặt trên Windows

Cài Python 3.12 x64 có Tcl/Tk. Từ thư mục gốc, tạo môi trường nếu chưa có. Máy chỉ dùng CPU thay `cu128` bằng `cpu`.

```powershell
py -3.12 -m venv experiment/.venv
experiment/.venv/Scripts/python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
experiment/.venv/Scripts/python.exe -m pip install ultralytics==8.4.226 pillow==13.0.0
```

**Checkpoint được bàn giao riêng.** Nếu chỉ có bản Git, liên hệ nhóm để nhận `SaveCapy-checkpoints.zip` kèm bài nộp. Đặt nguyên gói vào `demo/`. Trình cài chỉ lấy sáu file best.pt và kiểm tra SHA-256 theo metrics.csv để tránh ghi đè mã nguồn khi gặp gói cũ.

```powershell
experiment/.venv/Scripts/python.exe demo/install_checkpoints.py
experiment/.venv/Scripts/python.exe demo/demo.py
```

Nhấn **Chọn ảnh**, mở một ảnh JPG, PNG, WebP hoặc BMP trong [data/demo_test](data/demo_test/), đợi các ô chạy lần lượt rồi nhấn **Lưu bảng PNG**. Mỗi ô ghi số khung và confidence của từng dự đoán. Demo chỉ hỗ trợ ảnh tĩnh một lớp. [Chi tiết checkpoint và xử lý lỗi](demo/README.md). Xem [lưới ảnh 632 trên slide 23](data/demo_results/grid_fcu_632.png) và [cách biên dịch PDF](reports/README.md).
