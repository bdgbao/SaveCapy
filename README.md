# SaveCapy · Phát hiện capybara trên ảnh

[Thực nghiệm chính thức](experiment/repeat/RESULTS.md) · [Rà nhãn và đối chiếu sáu cấu hình](experiment/repeat/review/README.md) · [Dữ liệu](data/DATASET_SUMMARY.md)

## Chạy demo trên máy đã có môi trường

Từ thư mục gốc trong PowerShell, chạy

```powershell
experiment/.venv/Scripts/python.exe experiment/demo.py
```

Nhấn **Chọn ảnh** và mở một ảnh JPG, PNG, WebP hoặc BMP. Demo tự chạy lần lượt sáu cấu hình và hiện kết quả trên lưới 2 × 3. Hàng trên là YOLOv8s, hàng dưới là RT-DETR-L. Ba cột từ trái sang phải tương ứng với 25%, 50% và 100% dữ liệu huấn luyện. Mỗi ô ghi số khung phát hiện và mỗi khung ghi confidence. Chọn **Lưu bảng PNG** để lưu cả lưới ở độ phân giải 2400 × 1600.

Thử #632 bằng lệnh sau để tìm ảnh gốc sau khi giải nén dữ liệu. So sánh hai mô hình 100% ở mép nước. Một khung có thể bao cả bóng phản chiếu.

```powershell
Get-Item data/capybara/train/images/632_jpg.rf.5c4b8b771693c5a9eb77c7c171d3a6b4.jpg
```

## Cài đặt demo trên Windows

Cài Python 3.12 x64 có Tcl/Tk. Chạy từ thư mục gốc. Lệnh cuối cài các thư viện cho CPU hoặc GPU tùy bản PyTorch đã chọn.

```powershell
py -3.12 -m venv experiment/.venv
experiment/.venv/Scripts/python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
experiment/.venv/Scripts/python.exe -m pip install ultralytics==8.4.226 pillow==13.0.0
```

Máy chỉ dùng CPU có thể thay cu128 bằng cpu trong lệnh cài PyTorch. Demo tự chọn CUDA 0 khi có, nếu không sẽ dùng CPU. Nếu thiếu tkinter, bật Tcl/Tk trong bộ cài Python.

### Chuyển checkpoint sang máy demo

Nhận `SaveCapy-checkpoints.zip` cùng bài nộp. Giải nén vào thư mục gốc. Gói có sáu checkpoint, metrics.csv, mã demo và hai ảnh mẫu. Nếu chỉ nhận được bản Git, yêu cầu nhóm gửi kèm ZIP này. Với máy mới, giải nén ZIP vào thư mục trống, cài môi trường như trên và chọn `samples/632.jpg` hoặc `samples/426.jpg` để thử.

Git bỏ qua thư mục runs. Sao chép best.pt từ máy huấn luyện theo đúng đường dẫn dưới đây cho từng cấu hình cần trình diễn. Thay N bằng 25, 50 hoặc 100.

- `experiment/YOLOv8/runs/repeat/train_N/weights/best.pt`
- `experiment/RT-DETR/runs/repeat/train_N/weights/best.pt`

Dùng kèm [metrics.csv](experiment/repeat/metrics.csv) của cùng lượt. Demo kiểm tra SHA-256 trước khi nạp và lấy ngưỡng tối ưu F1 từ validation. Nếu báo sai mã băm, kiểm tra lại phiên bản file và đúng mức train. Dự đoán dùng imgsz 256, confidence đầu vào 0.001, tối đa 300 khung và NMS IoU 0.70 cho YOLO. Để xem đủ lưới cần cả sáu checkpoint. Nếu một cấu hình gặp lỗi, demo đánh dấu ô đó và tiếp tục chạy các ô còn lại.

## Chạy lại thí nghiệm

Báo cáo và slide dùng lượt 2, seed 42, 10 epoch, AdamW, lr0 = 0.0001. Giá trị warmup_bias_lr là 0.1 cho YOLOv8s và 0.0001 cho RT-DETR-L. Độ trễ suy luận trung vị gộp ba mức lần lượt là 6,0 và 20,8 ms/ảnh. Toàn lệnh predict mất 7,6 và 21,8 ms/ảnh. Demo còn tính thời gian cập nhật giao diện.

**Phiên bản nhãn** — Ảnh #16 được mở rộng khung sau lượt 2. Để đối chiếu với số liệu đã công bố, dùng data/capybara.zip tại [commit 3594d53](https://github.com/bdgbao/SaveCapy/blob/3594d53/data/capybara.zip) trong một bản sao riêng của dự án. Giải nén bản này trước khi đánh giá. Dùng nhãn hiện tại có thể làm thay đổi số đếm và khiến bước kiểm tra lỗi theo ảnh không khớp.

Xem [chuẩn bị dữ liệu và môi trường](experiment/README.md) và [thứ tự train, đánh giá, lập báo cáo](experiment/repeat/RESULTS.md). Cần hai trọng số COCO ban đầu trong experiment/YOLOv8/weights/yolov8s.pt và experiment/RT-DETR/weights/rtdetr-l.pt. Dùng thư mục train đích mới và giữ riêng bản kết quả cũ. Sau khi đánh giá, chạy hai lệnh sau để tái tạo bảng lỗi và các ảnh rà nhãn trên GPU.

```powershell
experiment/.venv/Scripts/python.exe experiment/export_repeat_errors.py
experiment/.venv/Scripts/python.exe experiment/review_boxes.py
```
