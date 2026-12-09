# Rà nhãn test capybara

**Giữ đủ tập test chính thức 134 ảnh.** Chưa lập tập test sạch bằng cách lọc theo lỗi. Ngoại lệ duy nhất: nhãn ảnh 16 đã được mở rộng sang phần thân sau trong `data/capybara.zip` sau lượt 2; các bảng kết quả vẫn dùng nhãn trước khi sửa và chưa đánh giá lại (ảnh hưởng tối đa một khung trên 265). Việc loại các ảnh mà cả hai mô hình đều sai sẽ làm thay đổi độ khó của phép đo. Nếu cần phiên bản hiệu đính, rà độc lập toàn bộ 134 ảnh, ẩn dự đoán, thống nhất khung ôm sát phần cơ thể nhìn thấy, bỏ bóng phản chiếu, phân xử ca mơ hồ bằng người thứ hai rồi lưu nhãn phiên bản mới. Đánh giá lại cùng sáu checkpoint và ngưỡng đã khóa, báo song song hai phiên bản.

Dùng [danh sách lỗi](../capybara_box_errors.csv) với ngưỡng riêng trên validation và IoU khớp 0.50. 19 ảnh có FP hoặc FN ở cả sáu cấu hình. Xếp theo tổng FP + FN giảm dần, hòa thì ưu tiên ID nhỏ. Một khung lệch có thể sinh cả FP và FN. Đây là mẫu chọn theo lỗi nên không dùng để ước lượng tỷ lệ sai nhãn toàn tập.

![15 ảnh có tổng lỗi cao nhất trong nhóm sai cả sáu](overview.jpg)

Nhấn số ảnh để xem ảnh gốc, nhãn và sáu dự đoán, theo thứ tự YOLOv8s rồi RT-DETR-L, mỗi mô hình 25%, 50%, 100%. Khung dự đoán xanh khớp nhãn, đỏ là FP. Màu nhãn chỉ để phân biệt các khung. [Số đếm 126 cặp ảnh và cấu hình](counts.csv).

| Ảnh | Nhận xét và quyết định sơ bộ |
|---|---|
| [212](212.jpg) | Rà lại. Đàn rất nhỏ trong cỏ. Có vật thể giống capybara ở phía phải chưa có khung, cần xác minh trên ảnh nguồn. |
| [321](321.jpg) | Rà lại. Nhiều khung cao hơn phần đầu nổi, chứa nhiều lau sậy và mặt nước. |
| [304](304.jpg) | Có sáu cá thể bơi. Kiểm tra cách bao phần thân dưới nước của con trái so với năm con còn lại. |
| [547](547.jpg) | Nhiều con che nhau. Rà cá thể bị cắt ở mép trái và phạm vi các khung giữa. |
| [299](299.jpg) | Rà hai mép ảnh. Có phần thân lớn bị cắt chưa có khung, cần thống nhất tiêu chí cho cá thể bị cắt. |
| [301](301.jpg) | Hai đầu nổi. Khung bên phải chứa nhiều nền phía trên, nên thu sát. |
| [66](66.jpg) | Khung con phía sau quá hẹp, bỏ lưng và chứa nhiều nền dưới đầu. Nên chỉnh. |
| [57](57.jpg) | Khung con lớn bị cắt ở giữa thân, còn phần lưng nhìn thấy sau con nhỏ. Nên chỉnh. |
| [426](426.jpg) | Giữ tạm. Con non chen nhau, vài con chỉ lộ đầu. Cần đối chiếu ảnh gốc trước khi thay số nhãn. |
| [539](539.jpg) | Giữ. Một capybara ở bên phải, chim ở phần còn lại dễ gây FP. |
| [31](31.jpg) | Rà lại cá thể nhỏ bên trái sát thân con trước, ảnh mờ và bị che. |
| [159](159.jpg) | Chưa đủ bằng chứng sửa. Cỏ che phần lớn con vật, biên thân mờ. |
| [391](391.jpg) | Rà phần bị che phía dưới và vật thể mờ ở hậu cảnh trước khi thêm nhãn. |
| [589](589.jpg) | Giữ hai nhãn. Hai cá thể sát nhau, ngược sáng dễ bị gộp. |
| [529](529.jpg) | Giữ tạm. Hai con nhỏ cạnh cột chồng lên nhau, dễ bị gộp. |

## Bốn ảnh còn lại sai cả sáu cấu hình

- [69](69.jpg) có cá thể nhỏ sát mép trái, giữ hai nhãn.
- [393](393.jpg) cần xác minh khung ở phần chân sau con lớn có thực sự là một cá thể riêng.
- [402](402.jpg) có đầu nhỏ nổi sau cá thể lớn, giữ hai nhãn.
- [499](499.jpg) cần xác minh hai khung chồng nhau ở bên phải trước khi kết luận trùng nhãn.

## Hai trường hợp được yêu cầu riêng

- [16](16.jpg) sai ở YOLOv8s 100% và RT-DETR-L 50%, 100%. Khung thật dừng ở x=172,25 dù lưng còn kéo dài tới khoảng x=218. Theo quy tắc bao phần nhìn thấy, cần mở rộng sang phải. IoU ở hai bản 100% là 0,498 và 0,425.
- [632](632.jpg) chỉ sai ở YOLOv8s 100%, IoU 0,491. Giữ một nhãn trên mặt nước. Dự đoán bao cả bóng phản chiếu. Một số khung khác cũng lấn xuống nước nhưng vẫn đạt IoU 0,50.
