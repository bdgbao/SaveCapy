# SaveCapy | Kịch bản thuyết trình và hỏi đáp

Lời thoại dưới đây dành cho phần RT-DETR-L, dữ liệu, độ đo và demo (slide 9–14 và 23 trong tổng số 25 slide). Phần này khoảng 5–6 phút, chưa tính thời gian mở ứng dụng. Các câu trong ngoặc vuông là gợi ý thao tác.

## 1. Lời thuyết trình

### Trang 9 · RT-DETR-L dự đoán như thế nào? · 40 giây

[Chỉ theo sơ đồ từ trái sang phải.]

“Giả sử trong ảnh có hai con capybara đứng sát nhau. Làm thế nào để mô hình tìm từng con mà hạn chế vẽ nhiều khung cho cùng một con?

RT-DETR-L tiếp cận bài toán bằng cách dự đoán một tập các đối tượng. Đầu tiên, mạng HGNetv2 trích xuất đặc trưng ở ba tỉ lệ. Hybrid encoder kết hợp thông tin về toàn cảnh với chi tiết ở từng vùng ảnh.

Ở đầu vào 256 × 256, mô hình chọn 300 vị trí có class score cao nhất trong 1.344 vị trí để khởi tạo query. Có thể hình dung mỗi query là một vị trí dành cho một dự đoán. Qua sáu lớp của Transformer decoder, mô hình điều chỉnh khung và confidence. Cuối cùng, ứng dụng chỉ hiển thị những khung đạt ngưỡng.”

### Trang 10 · RT-DETR-L học như thế nào? · 45 giây

“Quay lại ví dụ hai con capybara. Khi huấn luyện, nhóm có hai khung nhãn nhưng mô hình có tới 300 ứng viên. Thuật toán Hungarian sẽ chọn hai ứng viên khác nhau, mỗi ứng viên ghép với một con, sao cho tổng chi phí ghép là nhỏ nhất. Các ứng viên còn lại được dạy giảm điểm cho lớp capybara.

[Chỉ vào ba thành phần của hàm mất mát.]

Sau khi ghép, mô hình học từ ba tín hiệu. Varifocal Loss giúp confidence phản ánh chất lượng định vị. L1 đo sai lệch tọa độ. GIoU đánh giá mức độ khớp về hình học, kể cả khi hai khung chưa giao nhau.

Trong lúc huấn luyện, nhánh denoising dùng các query phụ để học cách khôi phục khung bị làm nhiễu hoặc loại các mẫu nhiễu mạnh. Khi dự đoán, mô hình bỏ nhánh phụ này. Cách học một–một giúp hạn chế dự đoán trùng, nên RT-DETR-L có thể suy luận mà không cần bước lọc NMS.”

### Trang 11 · Vì sao chọn hai mô hình? · 25 giây

“YOLOv8s dự đoán ở nhiều vị trí rồi lọc các khung trùng bằng NMS. RT-DETR-L học cách phân công các query cho từng đối tượng. Nhóm muốn biết chi phí tính toán tăng thêm có đáng khi cần tìm các con nhỏ hoặc đứng sát nhau hay không. Mô hình gốc RT-DETR-L có khoảng 32 triệu tham số, còn YOLOv8s có 11,2 triệu. Sau tinh chỉnh một lớp, hai con số là 32,81 và 11,14 triệu. Vì vậy, kết quả phản ánh cả kiến trúc lẫn quy mô mô hình.”

### Trang 12 · Dataset · 45 giây

“Để trả lời câu hỏi đó, nhóm dùng hai bộ dữ liệu. Bộ chính là FCU Capybara. Ở mức đầy đủ, nhóm dùng 3.111 ảnh huấn luyện, 134 ảnh validation để chọn mô hình và ngưỡng, cùng 134 ảnh test để đánh giá. Trong 134 ảnh test có 265 cá thể được gán nhãn.

Một ảnh gốc có thể có nhiều phiên bản tăng cường. Nếu bản sáng hơn vào train còn bản tối hơn vào test thì kết quả có thể lạc quan quá mức. Vì vậy, nhóm giữ các biến thể cùng một tập và tạo ba mức huấn luyện lồng nhau, 25%, 50% và 100%.

Bộ thứ hai, Hydrochoerus hydrochaeris, gồm 912 ảnh từ nguồn khác. Nhóm dành toàn bộ bộ này để kiểm tra khả năng tổng quát hóa.”

### Trang 13 · Kiểm tra nhãn · 35 giây

“Nhóm kế thừa khung nhãn từ Roboflow, dùng mã để kiểm tra định dạng và rà soát thủ công các trường hợp đáng ngờ. Chẳng hạn, bộ gốc có một lớp có tên 15 (mã 0 trong bản xuất gốc). Sau khi xem 30 ảnh mẫu và thấy các đối tượng là capybara, nhóm gộp lớp này vào lớp chính.

Khi một con bị che khuất hoặc có bóng phản chiếu, phạm vi khung có thể ảnh hưởng kết quả ghép. Sau khi sửa một khung ở ảnh 16, nhóm đã chấm lại sáu cấu hình. Ba cấu hình tăng một phát hiện đúng. Các kết quả chính vẫn dùng nhãn gốc. Tập test FCU chưa có ảnh hoàn toàn vắng capybara nên chưa đo được báo động giả trên cảnh trống.”

### Trang 14 · Evaluation metrics · 55 giây

“Có ba câu hỏi khi đánh giá. Mô hình báo đúng bao nhiêu, bỏ sót bao nhiêu và khoanh có sát không?

Đầu tiên, IoU là diện tích phần giao chia cho diện tích phần hợp của hai khung. Ở ngưỡng 0,5, một dự đoán được tính đúng khi khớp với một nhãn chưa được ghép và đạt mức chồng lấp yêu cầu.

Ví dụ, RT-DETR-L ở mức 100% trả về 257 khung trên FCU, trong đó 224 khung đúng. Lấy 224 chia 257, ta có Precision 87,2%. Nếu hỏi trong 265 con được gán nhãn, mô hình tìm được bao nhiêu, ta lấy 224 chia 265, được Recall 84,5%.

Để nhìn rộng hơn một ngưỡng confidence, nhóm dùng mAP50 và mAP50–95. Chỉ số thứ hai tăng dần yêu cầu về độ khít của khung. Cuối cùng, nhóm đo thời gian suy luận và huấn luyện để đánh giá chi phí sử dụng.”

**Câu chuyển sang phần kết quả** — “Với các độ đo này, mời thầy và các bạn xem liệu hai mô hình có mAP gần nhau thì có bỏ sót số lượng cá thể giống nhau hay không.”

### Gợi ý chuyển ý cho người trình bày kết quả ở trang 15–22

- **Trang 15.** Cả hai mô hình đạt mAP trên tập validation tốt nhất ở epoch 10 khi dùng toàn bộ dữ liệu. Nhóm chưa thể kết luận mô hình đã hội tụ. Cùng 10 epoch, số batch xử lý ở ba mức là 980, 1.950 và 3.890.
- **Trang 16–18.** Chênh lệch mAP50–95 trên FCU ở mức 100% rất nhỏ. Khi giữ ngưỡng từ validation, F1 của RT-DETR-L cao hơn trên FCU, còn YOLOv8s cao hơn trên tập ngoài. F1 phản ánh một ngưỡng, còn mAP tổng hợp nhiều mức Recall.
- **Trang 19–22.** Đối chiếu cùng nhãn cho thấy 34 khung chỉ RT-DETR-L phát hiện đúng và 4 khung chỉ YOLOv8s phát hiện đúng. Trong 20 khung nhỏ, 17 nằm ở ba ảnh 212, 304 và 321, nên khó tách tác động của kích thước khỏi mật độ.

### Trang 23 · Demo trực tiếp · 60–75 giây

[Trước giờ trình bày, mở ứng dụng và thử một ảnh. Lưới hiển thị lần lượt sáu cấu hình.]

```powershell
experiment/.venv/Scripts/python.exe demo/demo.py
```

1. [Chọn ảnh #632 bằng đường dẫn bên dưới.] “Mời thầy và các bạn chú ý phần bóng dưới mặt nước. Ảnh này chỉ có một con thật. Mục tiêu là khoanh con vật và loại phần bóng.”
2. [Chỉ ô trên cùng bên phải, YOLOv8s 100%.] “YOLOv8s cho confidence khoảng 94,3%, nhưng khung bao cả bóng. Khi đối chiếu nhãn, IoU chỉ đạt 0,491, vừa dưới mức 0,5.”
3. [Chỉ ô dưới cùng bên phải, RT-DETR-L 100%.] “Với cùng ảnh, khung của RT-DETR-L bám sát con vật hơn và đạt IoU khoảng 0,758. Ví dụ này cho thấy confidence cao chưa đảm bảo khung chính xác.”
4. [Lưu bảng PNG nếu cần. Nếu còn 20 giây, mở ảnh #3 và xem ô RT-DETR-L 100%.] “Đây là mèo thú bông. Mô hình vẫn báo capybara với confidence khoảng 84,6%. Đây là một báo nhầm. Trước khi dùng cho giám sát thực địa, nhóm cần kiểm tra thêm ảnh không chứa capybara và các vật thể dễ nhầm.”

**Câu chốt** — “Ở mức 100% trên FCU, RT-DETR-L có tổng số TP cao hơn 30 và số FP cao hơn 14 so với YOLOv8s. Với ảnh đàn đông, em sẽ ưu tiên giảm bỏ sót và để người kiểm tra lại. Khi cần duyệt nhanh nhiều ảnh, YOLOv8s có lợi thế tốc độ.”

Ảnh dùng trực tiếp từ thư mục dự án

- #632 · Bóng phản chiếu, sau khi giải nén [FCU](../data/capybara.zip) mở data/capybara/train/images/632_jpg.rf.5c4b8b771693c5a9eb77c7c171d3a6b4.jpg
- [#3 · Mèo thú bông](../data/demo_test/55dddc59-8ea1-4d4f-82c4-78c1e17a4178.jpg)
- Nếu không mở được ứng dụng, dùng [lưới ảnh 632 đã lưu](../data/demo_results/grid_fcu_632.png) và nói rõ đây là kết quả lưu sẵn.

## 2. Câu hỏi phản biện

### RT-DETR-L

**1. RT-DETR-L là gì? Tại sao gọi là real-time?**

RT-DETR là Real-Time Detection Transformer, L là phiên bản Large. Thiết kế giảm chi phí attention và bỏ bước NMS. Trên GPU của nhóm, trung vị suy luận là 20,8 ms/ảnh. Khả năng đáp ứng thời gian thực còn tùy phần cứng và toàn bộ ứng dụng. Nhóm chưa thử video trực tiếp.

**2. Vì sao chỉ dùng self-attention trên bản đồ đặc trưng thô nhất?**

Ảnh 256 × 256 cho bản đồ S5 có 8 × 8 vị trí, còn S3 có 32 × 32. Self-attention đầy đủ xét 4.096 cặp trên S5 so với hơn một triệu cặp trên S3 cho mỗi đầu attention. AIFI lấy ngữ cảnh trên S5, sau đó CCFF kết hợp các tỉ lệ. Tỉ lệ này chỉ mô tả số cặp attention.

**3. Chỉ có một lớp, tại sao cần 300 query?**

Số lớp cho biết loại đối tượng. Số query cho biết số vị trí dự đoán ứng viên. Một ảnh có thể có nhiều con cùng lớp. Nhóm sử dụng cấu hình có sẵn và chưa khảo sát số query tối ưu.

**4. Hungarian matching khác NMS thế nào?**

Hungarian ghép dự đoán với nhãn chuẩn khi huấn luyện, tối ưu tổng chi phí cho cả ảnh. NMS so sánh các khung dự đoán với nhau khi suy luận, giữ khung có confidence cao và loại khung chồng lấp quá mức. Khi chạy demo không có nhãn chuẩn để ghép Hungarian.

**5. Ghép một–một có đảm bảo không bao giờ trùng khung?**

Không. Đây là tín hiệu giám sát lúc học. Khi suy luận, mô hình vẫn có thể tách một con thành nhiều khung hoặc gộp hai con vào một khung.

**6. Vì sao cần cả L1 và GIoU? Các hệ số 5 và 2 là gì?**

L1 phạt sai lệch tọa độ. GIoU bổ sung thông tin hình học bằng cách trừ khỏi IoU tỉ lệ diện tích trống trong hình chữ nhật nhỏ nhất bao cả hai khung. Khi hai khung rời nhau, IoU bằng 0 nhưng GIoU vẫn phân biệt được nhiều vị trí. Trong hàm mất mát chính, nhóm dùng trọng số mặc định 1 cho VFL, 5 cho L1 và 2 cho GIoU. Còn có các thành phần mất mát phụ. Nhóm chưa tối ưu riêng các trọng số này.

**7. So sánh có công bằng khi hai mô hình khác kích thước và tốc độ học?**

Cùng dữ liệu, khởi tạo từ COCO, 10 epoch, ảnh 256, batch 8, AdamW, lr0 = 0,0001 và seed 42. Khác biệt đáng lưu ý là tốc độ học của bias khi bắt đầu warmup. RT-DETR-L dùng 0,0001 ở cả ba mức sau khi cấu hình 0,1 cho kết quả rất thấp ở 25% và 50%. YOLOv8s giữ 0,1. Nhóm chưa chạy đối chứng thay đổi này cho YOLOv8s, nên chỉ so sánh hai cấu hình cụ thể.

**8. RT-DETR-L có tốt hơn YOLOv8s không?**

Ở 100% trên FCU, mAP50–95 của YOLOv8s và RT-DETR-L lần lượt là 0,527 và 0,528. Hai lượt chạy chưa đủ để xác định mô hình có ưu thế ổn định. RT-DETR-L có recall cao hơn tại ngưỡng đã chọn, còn YOLOv8s nhanh hơn khoảng 3,5 lần khi gộp ba mức trên GPU của nhóm. Trên bộ ngoài, RT-DETR-L có mAP50–95 cao hơn ở cả ba mức trong cả hai lượt.

### Dataset

**9. Vì sao không chia ngẫu nhiên từng file theo 70/15/15?**

Ảnh tăng cường cùng nguồn rất giống nhau. Nhóm ưu tiên tách nguồn, giữ một đại diện mỗi tên gốc cho validation và test, đồng thời giữ các biến thể hợp lệ cho train. Do đó tỉ lệ số file khác tỉ lệ số nguồn. 3.111 ảnh train đến từ 627 ảnh gốc, không phải 3.111 cảnh độc lập.

**10. Ảnh #632 nằm trong thư mục train, sao lại đem ra test?**

Các file trong data/protocol quyết định vai trò từng ảnh khi chạy. Đúng đường dẫn #632 ở trên có trong test.txt và vắng mặt ở cả ba danh sách train. Tên thư mục phản ánh cách lưu file trước khi lập giao thức seed 42.

**11. Vì sao chọn 25%, 50%, 100%? Seed 42 có ý nghĩa gì?**

Nhóm muốn xem hiệu quả thay đổi ra sao khi tăng dữ liệu. Các tập lồng nhau giúp giữ lại mẫu ở mức nhỏ khi tăng lên mức lớn. Seed cố định giúp tái tạo phép chia. Số 42 không có lợi thế đặc biệt và không bảo đảm các lượt huấn luyện giống hệt nhau.

**12. Từ 25% lên 50% chỉ thay đổi lượng dữ liệu thôi sao?**

Không. Có 470 ảnh cùng trạm camera trong mức 50% và 100%, còn mức 25% không có. Thành phần bối cảnh cũng thay đổi. Tập test không có ảnh của trạm này, nên chưa đo được hiệu quả trên chính bối cảnh đó.

**13. Dựa vào đâu để gộp lớp 15? Nhóm tự gán nhãn bao nhiêu ảnh?**

Nhãn gốc do bộ dữ liệu cung cấp. Nhóm kiểm tra 30 ảnh mẫu có lớp 15 trước khi gộp. Đây là kiểm tra mẫu, chưa xác minh độc lập toàn bộ 1.036 khung của lớp này. Việc xem khoảng 20 ảnh khó để hiểu quy ước đóng khung là một bước khác.

**14. Sửa ảnh #16 sau thực nghiệm có ảnh hưởng kết quả không?**

Nhóm dùng nhãn gốc cho kết quả chính vì đã xem dự đoán trước khi sửa. Bảng 13 ở §4.7 chấm lại đủ 134 ảnh, giữ nguyên sáu checkpoint và ngưỡng. YOLOv8s 100% và RT-DETR-L 50%, 100% mỗi cấu hình tăng 1 TP, giảm 1 FP và 1 FN. Ba cấu hình khác giữ nguyên. Nhóm chưa tính lại mAP với nhãn mới.

**15. Tại sao bộ ngoài có điểm cao hơn? Có thể khẳng định tổng quát hóa tốt không?**

Trung vị diện tích khung là 19,9% ở bộ ngoài và 15,4% trên FCU test. Khung lớn hơn có thể dễ phát hiện hơn. Hai nguồn cũng khác về cảnh và cách gán nhãn. Chưa tách riêng các yếu tố này hay đánh giá khả năng chuyển sang nguồn thứ ba.

### Evaluation metrics

**16. Confidence, IoU 0,5 và IoU 0,7 có gì khác nhau?**

Confidence dùng để giữ hoặc bỏ dự đoán. IoU 0,5 dùng để ghép dự đoán với nhãn khi tính Precision và Recall. Ngưỡng 0,7 trong demo dùng cho NMS của YOLOv8s giữa các khung dự đoán. RT-DETR-L không cần NMS truyền thống.

**17. Nếu hai khung cùng phát hiện đúng một con thì tính thế nào?**

Nếu cả hai còn lại sau lọc và chỉ có một nhãn phù hợp, tối đa một khung được tính TP. Khung dư là FP. Nếu chỉ có một dự đoán với IoU 0,491 cho một nhãn thì có một FP và một FN.

**18. Vì sao không dùng Accuracy?**

Trong phát hiện đối tượng, ảnh có rất nhiều vùng nền có thể chọn. Không có cách đếm TN tự nhiên như phân loại một nhãn mỗi ảnh. Precision và Recall đo trực tiếp báo nhầm và bỏ sót theo từng khung.

**19. Tại sao chọn ngưỡng theo F1 trên validation?**

F1 = 2PR/(P+R) cân bằng Precision và Recall. Nhóm chọn ngưỡng riêng cho từng cấu hình trên validation rồi giữ nguyên khi chấm FCU test và bộ ngoài. Chọn lại trên test sẽ làm kết quả phụ thuộc vào chính dữ liệu dùng để đánh giá.

**20. Một lớp thì mAP có ý nghĩa gì? Vì sao mAP50–95 thường thấp hơn?**

Ở mỗi IoU, mAP bằng AP của lớp capybara. AP tóm tắt đường Precision–Recall khi quét các mức confidence. mAP50–95 trung bình kết quả ở 10 ngưỡng IoU, từ 0,50 đến 0,95 cách nhau 0,05. Các ngưỡng cao phạt khung định vị lệch nhiều hơn.

**21. Vì sao mAP gần nhau nhưng Recall khác nhau?**

mAP tổng hợp nhiều điểm trên đường Precision–Recall. Recall trong bảng đo tại một ngưỡng confidence cụ thể của từng cấu hình. Hai đường có diện tích gần nhau vẫn có thể cho hai điểm vận hành khác nhau.

**22. Có thể tính Precision khi tất cả ảnh đều có capybara không?**

Được. Ảnh có capybara vẫn có thể chứa khung dư hoặc khung khoanh nhầm nền. Điều chưa đo được là khả năng báo động giả trên ảnh hoàn toàn không có capybara. Có thể bổ sung tập âm độc lập và đo tỉ lệ ảnh âm bị báo nhầm ít nhất một lần.

### Demo

**23. Chuyển 25% sang 100% có phải đổi confidence không?**

Ứng dụng đổi sang checkpoint huấn luyện với lượng dữ liệu tương ứng, đồng thời lấy ngưỡng riêng của checkpoint đó. Ứng dụng kiểm tra SHA-256 theo metrics.csv trước khi nạp trọng số.

**24. Vì sao demo một cấu hình trước đây mất 165–238 ms khi bảng chỉ ghi 6,0–20,8 ms?**

6,0 và 20,8 ms là trung vị suy luận của hai mô hình trên nhiều ảnh, gộp ba mức dữ liệu. 165 và 238 ms là trung vị 5 lần từ khi nhấn nút tới lúc giao diện hiển thị ảnh #632 ở mức 100%, sau khi nạp mô hình. Thời gian này không áp dụng cho toàn lưới. Phép đo sau gồm vẽ khung và cập nhật giao diện. Không lấy hiệu hai số để suy ra chính xác chi phí giao diện.

**25. Tại sao RT-DETR-L nhận nhầm mèo thú bông với confidence cao?**

Mô hình có thể phản ứng với đặc điểm giống dữ liệu huấn luyện. Một ảnh chưa đủ xác định đặc điểm nào gây nhầm. Điểm 0,8455 là đầu ra của mô hình, chưa được hiệu chuẩn thành xác suất đúng. Có thể bổ sung thú bông và loài dễ nhầm vào tập âm rồi đánh giá trên ảnh độc lập.

**26. YOLOv8s 100% không phát hiện gì trên 8 ảnh mới, có phải mô hình bị lỗi?**

Ở ngưỡng 0,6025, không có khung nào được giữ trên 8 ảnh đó. Một số ảnh là đồ chơi nên không phát hiện có thể là phù hợp. Riêng ảnh đàn #5, confidence cao nhất khoảng 0,584, dưới ngưỡng. Không nên hạ ngưỡng ngay trên các ảnh demo rồi dùng kết quả đó để kết luận mô hình tốt hơn.

**27. Có thể dùng số box để đếm đàn hay xử lý video không?**

Số khung chỉ ước lượng số cá thể nhìn thấy trong một ảnh. Đếm đàn còn bị ảnh hưởng bởi che khuất, trùng khung và bỏ sót. Demo hiện chỉ xử lý ảnh tĩnh một lớp. Video cần thêm theo dõi qua khung hình và đánh giá đếm trùng.

## 3. Bảng ôn nhanh trước giờ trình bày

| FCU test, train 100% | TP | FP | FN | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8s | 194 | 19 | 71 | 0,911 | 0,732 | 0,859 | 0,527 |
| RT-DETR-L | 224 | 33 | 41 | 0,872 | 0,845 | 0,866 | 0,528 |

| Ngưỡng confidence từ validation | 25% | 50% | 100% |
|---|---:|---:|---:|
| YOLOv8s | 0,3513 | 0,4555 | 0,6025 |
| RT-DETR-L | 0,5742 | 0,6591 | 0,6316 |

**Khi thiếu thời gian**, giữ ba ví dụ để giải thích xuyên suốt. Hai con đứng sát nhau minh họa ghép một–một. 224/257 và 224/265 phân biệt Precision với Recall. Ảnh #632 phân biệt confidence với IoU.

**Nguồn đối chiếu** — [Slide](../reports/slides/slides.pdf) · [Báo cáo](../reports/report/report.tex) · [Chia tập](../data/protocol/manifest.json) · [Kết quả lượt 2](../experiment/repeat/metrics.csv) · [Lỗi theo khung](../experiment/repeat/capybara_box_errors.csv) · [Demo](../demo/detect_repeat.py) · [8 ảnh bổ sung](../data/demo_results/results.csv)
