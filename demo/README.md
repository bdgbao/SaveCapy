# Demo phát hiện capybara

[Cài đặt Python và PyTorch](../README.md#demo) · [Ảnh thử](../data/demo_test/) · [Bảng kết quả mẫu](../data/demo_results/grid_8.png)

Từ thư mục gốc, đặt gói bàn giao vào `demo/SaveCapy-checkpoints.zip` và chạy trong PowerShell.

```powershell
experiment/.venv/Scripts/python.exe demo/install_checkpoints.py
experiment/.venv/Scripts/python.exe demo/demo.py
```

- [install_checkpoints.py](install_checkpoints.py) chỉ đọc sáu trọng số từ gói bàn giao. Gói bàn giao mới chỉ cần sáu tệp trọng số. Một số gói cũ có thêm README và mã demo của phiên bản trước, nên tránh giải nén toàn bộ vào repo. Nếu có trọng số khác SHA-256, trình cài dừng và giữ nguyên file trên máy.
- [demo.py](demo.py) hiển thị lưới 2 × 3 sau khi chọn một ảnh, cho phép lưu PNG 2400 × 1600. Sau lần mở ảnh đầu tiên, ứng dụng lưu tối đa sáu mô hình trong RAM hoặc VRAM để sử dụng lại. Khởi động lại ứng dụng sau khi đổi trọng số. Nếu một checkpoint gặp lỗi, các ô còn lại vẫn tiếp tục chạy.
- [detect_repeat.py](detect_repeat.py) kiểm tra SHA-256 và lấy ngưỡng từ [metrics.csv](../experiment/repeat/metrics.csv). Dữ liệu vào dùng imgsz 256, conf 0,001, max_det 300, NMS IoU 0,70 cho YOLOv8s. Mỗi ô chỉ giữ những khung đạt ngưỡng F1 tốt nhất trên validation.
- Trọng số nằm trong `experiment/YOLOv8/runs/repeat/train_N/weights/best.pt` và `experiment/RT-DETR/runs/repeat/train_N/weights/best.pt`, N là 25, 50 hoặc 100. Máy đã có đúng sáu file có thể bỏ qua bước cài ZIP.
- Không cần giải nén hai bộ dữ liệu để dùng ảnh riêng. Ảnh thử có cả đồ chơi để kiểm tra báo nhầm. Các ảnh này chưa có nhãn chuẩn, nên không dùng để tính mAP.

## Ảnh minh họa

- [Ảnh 632](../data/demo_results/grid_fcu_632.png) và [ảnh 217](../data/demo_results/grid_fcu_217.png) thuộc FCU Capybara v1, Roboflow Universe, CC BY 4.0. Xem [nguồn và cách chia](../data/DATASET_SUMMARY.md). Dùng [giao thức test](../data/protocol/test.txt) để tìm đúng ảnh.
- [Danh sách tám ảnh thử và 48 kết quả](../data/demo_results/results.csv) ánh xạ từng mã ảnh sang tên tệp. Ví dụ, ảnh 3 là mèo thú bông và ảnh 8 là ví dụ trong báo cáo. Repo chưa ghi tác giả hoặc nguồn gốc riêng của tám ảnh thử này. Chúng không thuộc hai tập đánh giá.
