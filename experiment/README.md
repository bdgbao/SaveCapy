# Thực nghiệm

[Số liệu chính thức, lượt 2](repeat/RESULTS.md) · [Báo cáo, §4](../reports/report/report.pdf) · [Slide 15–23](../reports/slides/slides.pdf)

| Phần | Slide | Nguồn dữ liệu |
|---|---:|---|
| [Quá trình huấn luyện](repeat/validation.png) | 15 | [mAP50–95 validation qua 60 epoch](repeat/train_times.csv) |
| [1. Kiểm thử FCU](experiments/01_fcu/) | 16 | Cột dataset = capybara trong [metrics.csv](repeat/metrics.csv) |
| [2. Đánh giá ngoài](experiments/02_external/) | 17 | Cột dataset = hydrochoerus_hydrochaeris |
| [F1 tại ngưỡng chọn trên tập validation](repeat/RESULTS.md) | 18 | Cột f1 của cả ba tập trong metrics.csv |
| [3. Chất lượng và chi phí](experiments/03_cost/) | 19 | [1.200 lần đo](repeat/latency_raw.csv) |
| [4. Độ ổn định](beyond_analysis/01_repeatability/) | 20 | Lượt 1 và lượt 2, đối chứng warmup |
| [5. Phân tích lỗi](beyond_analysis/02_errors/) | 21 | [FP và FN theo khung](repeat/capybara_box_errors.csv) |

## Tái tạo hình từ kết quả đã lưu

Chạy từ thư mục gốc, dùng môi trường trong [README](../README.md#demo). Chỉ cần NumPy, Matplotlib cùng dữ liệu đã có trong Git. Không cần GPU hoặc checkpoint.

```powershell
experiment/.venv/Scripts/python.exe experiment/make_figures.py
```

Lệnh trên tạo bảy biểu đồ, gồm [Hình 7](repeat/validation.png) và [Hình 8](../reports/report/chart_map.png), cùng hai CSV. [Đối chiếu từng khung](repeat/paired_detections.csv) dùng tên ảnh và chỉ số khung chuẩn để so sánh hai tập FN. [Khung nhỏ ở mức 100%](repeat/small_boxes_100.csv) liệt kê số khung dưới 2% diện tích ảnh cùng số FN theo ảnh. [Phiên bản nhãn đi kèm CSV lỗi](repeat/error_labels.txt) chọn khung ảnh 16 trong [mã đối chiếu](pipeline/label_versions.py) ngay cả khi ZIP đã được hiệu đính. Kết quả chính dùng 20, 80, 88 và 77 khung theo kích thước. Phiên bản mới có 20, 79, 89 và 77. Trên nhãn gốc, tỉ lệ bỏ sót ở nhóm 2–10% lần lượt là 36/80 và 18/80 khi dùng đủ dữ liệu.

## Tái tạo Bảng 13 và lưới ảnh 632

Dùng [môi trường demo và sáu checkpoint lượt 2](../demo/README.md). Giải nén FCU vào `data/` nếu chưa có. Dùng được cả hai phiên bản nhãn ảnh 16. Chạy từ gốc repo.

```powershell
experiment/.venv/Scripts/python.exe experiment/pipeline/compare_labels.py
```

Script chạy CPU trên 134 ảnh với ngưỡng đã cố định trên tập validation. Mỗi bộ dự đoán được ghép với cả hai phiên bản nhãn. Script kiểm tra số đếm gốc với `metrics.csv` trước khi ghi [bảng đối chiếu](repeat/label16_comparison.csv) và [lưới 632](../data/demo_results/grid_fcu_632.png). Lệnh này giữ nguyên nhãn, CSV lỗi và mAP. Chỉ dùng với checkpoint và chỉ số gốc của lượt 2.

## Tái lập huấn luyện và đánh giá

Dùng bản clone riêng, Windows, GPU NVIDIA có CUDA và nvidia-smi. Lệnh train dừng nếu thư mục đích đã tồn tại. Các lệnh đánh giá thay thế CSV, hình và bảng trong repeat/. Không cài gói demo vào bản clone dùng huấn luyện.

### 1. Dữ liệu

Dùng [giao thức seed 42](../data/protocol/manifest.json). Ảnh #16 đã được sửa nhãn sau lượt 2. Để dùng đúng nhãn công bố, chạy lệnh Git đầu tiên bên dưới trên bản clone mới có lịch sử đầy đủ. Nếu nghiên cứu với nhãn mới, bỏ qua lệnh đầu tiên và ghi rõ phiên bản khi so sánh.

```powershell
git restore --source=b745b53 -- data/capybara.zip
Expand-Archive -LiteralPath data/capybara.zip -DestinationPath data
Expand-Archive -LiteralPath data/hydrochoerus_hydrochaeris.zip -DestinationPath data
```

Giữ tệp [external_eval.yaml](../data/hydrochoerus_hydrochaeris/external_eval.yaml) ở thư mục bộ ngoài. Các danh sách trong data/protocol/ đã tách nhóm ảnh nguồn. Không tạo lại split theo tên thư mục.

### 2. Môi trường và trọng số COCO

```powershell
py -3.12 -m venv experiment/.venv
$python = "experiment/.venv/Scripts/python.exe"
& $python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install ultralytics==8.4.226 pillow==13.0.0 scipy pyyaml matplotlib numpy
New-Item -ItemType Directory -Force experiment/YOLOv8/weights,experiment/RT-DETR/weights
Invoke-WebRequest https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt -OutFile experiment/YOLOv8/weights/yolov8s.pt
Invoke-WebRequest https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt -OutFile experiment/RT-DETR/weights/rtdetr-l.pt
```

Các phiên bản đầy đủ ở [YOLOv8](YOLOv8/requirements-lock.txt) và [RT-DETR](RT-DETR/requirements-lock.txt). Cấu hình nền nằm trong [YOLOv8/config.json](YOLOv8/config.json) và [RT-DETR/config.json](RT-DETR/config.json). [repeat_train.py](pipeline/repeat_train.py) đặt warmup_bias_lr bằng 0,1 cho YOLOv8s và 0,0001 cho RT-DETR-L ở cả ba mức. Cùng AdamW, lr0 = 0,0001, batch 8, 10 epoch, ảnh 256, FP32, seed 42. deterministic=false.

### 3. Chạy tuần tự trong cùng phiên PowerShell

```powershell
$env:PYTHONUTF8 = "1"
$python = "experiment/.venv/Scripts/python.exe"
& $python experiment/pipeline/repeat_train.py
& $python experiment/pipeline/repeat_eval.py
& $python experiment/pipeline/repeat_report.py
& $python experiment/pipeline/export_repeat_errors.py
& $python experiment/pipeline/review_boxes.py
& $python experiment/make_figures.py
```

- Train tạo sáu thư mục theo mẫu `experiment/<model>/runs/repeat/train_N/`. Mỗi lượt khởi tạo lại từ COCO.
- Eval chọn ngưỡng trên validation, chấm test và bộ ngoài, xuất ảnh xếp hạng và đo tốc độ. Các ảnh xếp hạng dùng confidence 0,25, khác ngưỡng chấm Precision/Recall.
- Report đối chiếu SHA-256, nhật ký train, 18 hàng metrics và 1.200 lần đo trước khi viết [RESULTS.md](repeat/RESULTS.md) và [thời gian và mAP trên tập validation của 60 epoch](repeat/train_times.csv).
- Hai lệnh phân tích lỗi xuất CSV và [ảnh đối chiếu](repeat/review/README.md). Lệnh cuối dựng bảy biểu đồ và hai CSV phân tích lỗi.

### 4. Đối chứng lượt đầu

Các lệnh sau chỉ phục vụ nghiên cứu độ ổn định và nguyên nhân RT-DETR-L hội tụ kém. Dùng bản sao riêng nếu cần tạo lại lượt đầu. Để dựng hình từ các CSV đã bàn giao, chỉ cần chạy make_figures.py.

```powershell
& ./experiment/run_all.ps1
& $python experiment/pipeline/check_bias.py
& $python experiment/pipeline/recheck.py
& $python experiment/pipeline/report_recheck.py
& $python experiment/RT-DETR/train_corrected.py
& $python experiment/pipeline/evaluate_corrected.py
& $python experiment/pipeline/benchmark_corrected.py
```

Xem [lượt ban đầu](RESULTS.md), [kiểm tra ngưỡng và warmup](recheck/RESULTS.md) và [RT-DETR-L đã sửa](RT-DETR/corrected/RESULTS.md). Khi so sánh hai lượt, dùng mAP của YOLOv8s từ comparison.csv và của RT-DETR-L từ RT-DETR/corrected/metrics.csv. Các dự đoán gốc của RT-DETR-L trong comparison.csv thuộc cấu hình warmup ban đầu.
