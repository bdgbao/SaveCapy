# Thực nghiệm YOLOv8s và RT-DETR-L

**RT-DETR-L** · Xem [kết quả huấn luyện lại cả ba mức với warmup_bias_lr=0.0001](RT-DETR/corrected/RESULTS.md) để lấy số liệu test mới. Các số RT-DETR-L bên dưới thuộc lượt gốc.

Chạy các lệnh PowerShell từ thư mục gốc SaveCapy. Mỗi kiến trúc có một thư mục riêng chứa mã khởi chạy, cấu hình, trọng số đầu vào và các lần chạy. Mã dùng chung nằm trong `common.py`. Hai mô hình cùng nhận nhãn lớp 0 là capybara.

## Chuẩn bị

Giải nén hai ZIP trong `data/` theo hướng dẫn ở [tóm tắt dữ liệu](../data/DATASET_SUMMARY.md). Giữ cấu trúc thư mục vì các danh sách ảnh trong `data/protocol/` dùng đường dẫn tương đối. Tạo môi trường trên máy Windows có GPU NVIDIA:

```powershell
py -3.12 -m venv experiment/.venv
experiment/.venv/Scripts/python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
experiment/.venv/Scripts/python.exe -m pip install ultralytics scipy pyyaml
```

Trọng số COCO ban đầu đặt ở `YOLOv8/weights/yolov8s.pt` và `RT-DETR/weights/rtdetr-l.pt` bên trong thư mục này. Mỗi trình chạy lưu phiên bản thư viện và GPU vào `requirements-lock.txt` và `environment.json` ở thư mục của mô hình.

## Thiết kế

Mỗi kiến trúc được tinh chỉnh độc lập từ trọng số COCO ở ba mức dữ liệu 25%, 50% và 100%, tương ứng 778, 1.556 và 3.111 ảnh. Cả sáu lượt dùng 134 ảnh xác thực cố định. Chọn checkpoint theo tiêu chí fitness trên xác thực của Ultralytics. Đánh giá checkpoint đã chọn trên 134 ảnh kiểm thử nội bộ và 912 ảnh ngoài. Trong tập ngoài, chế độ val đọc ảnh từ train/images theo external_eval.yaml.

Các lựa chọn cho lần thực nghiệm này gồm 10 epoch, kích thước 256, batch 8, AdamW với tốc độ học ban đầu 0,0001, một epoch khởi động và seed 42. Kích thước 256 khớp độ phân giải tập chính. Mỗi mô hình dùng bộ tiền xử lý và hậu xử lý của Ultralytics dành cho kiến trúc đó. Tắt AMP và dùng số thực 32 bit. Các cấu hình JSON là đầu vào cho mã chạy. Tệp args.yaml trong mỗi lượt ghi lại cả các mặc định của thư viện.

## Chạy lại

```powershell
experiment/.venv/Scripts/python.exe experiment/YOLOv8/run.py
experiment/.venv/Scripts/python.exe experiment/RT-DETR/run.py
```

Thêm `--percent 25` để chạy một mức dữ liệu. Chạy tuần tự trên một GPU để đo tốc độ trong điều kiện tương đương. Trình chạy tiếp tục từ last.pt khi checkpoint còn trạng thái tối ưu hóa và bỏ qua các bước đã hoàn thành. Khi đổi cấu hình, chuyển thư mục runs cũ sang nơi lưu trữ riêng trước khi khởi chạy một thực nghiệm mới.

## Đọc kết quả

- `runs/train_25/`, `train_50/`, `train_100/` chứa args.yaml, results.csv, biểu đồ, weights/best.pt và weights/last.pt.
- `runs/test_*/` và `runs/external_*/` chứa kết quả đánh giá, ảnh mẫu có nhãn và dự đoán, biểu đồ do thư viện tạo và metrics.json. Mỗi lần đánh giá dùng batch 1, ngưỡng confidence 0,001 để tính đường cong precision–recall.
- So sánh Precision, Recall, mAP50 và mAP50–95 trên cùng tập và cùng mức dữ liệu. Trong metrics.json, milliseconds_per_image tách thời gian tiền xử lý, suy luận và hậu xử lý. Nếu quy đổi sang FPS suy luận thì lấy 1000 chia cho số mili giây suy luận mỗi ảnh.
- Đối chiếu các ảnh val_batch có hậu tố labels và pred để minh họa dự đoán đúng, bỏ sót hoặc nhận nhầm. Nhóm 470 ảnh trạm camera chỉ xuất hiện từ mức 50%. Khi phân tích các mức train, ghi nhận thay đổi thành phần cảnh. Cả bộ kiểm thử nội bộ và bộ ngoài đều thiếu ảnh nền để đo báo động giả trên cảnh vắng capybara.

Để chạy sáu lượt theo thứ tự tăng dần lượng dữ liệu, ghi nhật ký riêng cho từng lượt rồi tạo bảng và biểu đồ tổng hợp, chạy từ thư mục gốc:

```powershell
& ./experiment/run_all.ps1
```

Mỗi nhật ký nằm ở `experiment/<thư mục mô hình>/run_<phần trăm>.log`. Sau khi đủ 12 phép đánh giá, `comparison.csv` và `comparison.png` nằm ngay trong `experiment/`.


## Khôi phục môi trường và trọng số

Hai tệp trọng số ban đầu đến từ bản phát hành v8.3.0 của Ultralytics. Nếu chạy trên máy khác, tải tệp tương ứng vào thư mục weights của từng mô hình. [YOLOv8s](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt) · [RT-DETR-L](https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt)

Môi trường đã chạy dùng Python 3.12, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 và Ultralytics 8.4.226. Để cài lại đúng phiên bản, dùng chỉ mục CUDA cho hai gói torch trước rồi dùng danh sách khóa:

```powershell
experiment/.venv/Scripts/python.exe -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
experiment/.venv/Scripts/python.exe -m pip install -r experiment/YOLOv8/requirements-lock.txt
```

Kết quả tổng hợp nằm trong [RESULTS.md](RESULTS.md). Mã `examples.py` dùng checkpoint mức 100% để chọn ví dụ từ tập kiểm thử theo thứ tự danh sách ảnh, tối đa ba ảnh dự đoán đúng hoàn toàn và ba ảnh có lỗi cho mỗi mô hình. Khi minh họa, ngưỡng tin cậy là 0,25 và ngưỡng IoU ghép dự đoán với nhãn là 0,5. Bên trái là nhãn thật, bên phải là dự đoán. Màu xanh lá chỉ cặp ghép đúng, màu cam chỉ đối tượng bị bỏ sót và màu đỏ chỉ dự đoán thừa. Tên ảnh nguồn và các số TP, FP, FN được ghi trong `runs/examples_100/index.json`.

## Chạy lại các phép kiểm tra

Từ thư mục gốc, chạy lần lượt trong PowerShell. Chờ từng lệnh hoàn thành để các tác vụ không tranh GPU.

```powershell
experiment/.venv/Scripts/python.exe experiment/check_bias.py
experiment/.venv/Scripts/python.exe experiment/ranked_samples.py
experiment/.venv/Scripts/python.exe experiment/examples.py
experiment/.venv/Scripts/python.exe experiment/recheck.py
experiment/.venv/Scripts/python.exe experiment/report_recheck.py
```

Hai lượt đối chứng dùng trọng số COCO ban đầu, chỉ đổi learning rate khởi động của bias. Ảnh minh họa dùng tham số IoU 0,70 cho NMS của YOLOv8s. Bảng [kiểm tra lại](recheck/RESULTS.md) dùng sáu checkpoint gốc cho P/R và tốc độ. Trong thư mục `recheck`, `fixed_pr.csv` chứa ngưỡng và số đếm trên từng tập, `latency_raw.csv` chứa từng lần đo, `latency.csv` chứa các phân vị theo giai đoạn.
