# Tóm tắt bộ dữ liệu phát hiện chuột lang nước

YOLOv8 và RT-DETR-L dùng bộ dữ liệu chính trong `data/capybara/` để huấn luyện và đánh giá nội bộ. Bộ dữ liệu trong `data/hydrochoerus_hydrochaeris/` dành cho đánh giá độc lập. Các thống kê ban đầu được kiểm tra ngày 28/11/2026. Bảng đầu tiên dưới đây là cách chia dùng cho thực nghiệm từ ngày 30/11/2026.

## Các tập dùng cho thực nghiệm từ ngày 30/11/2026

Giải nén `capybara.zip` và `hydrochoerus_hydrochaeris.zip` ngay trong thư mục `data/`. Hai mô hình dùng chung [cấu hình huấn luyện 100%](protocol/primary_100.yaml), [50%](protocol/primary_50.yaml) và [25%](protocol/primary_25.yaml). Mỗi danh sách ảnh trỏ tới vị trí của ảnh sau khi giải nén. Trong [bảng phân chia dữ liệu thực nghiệm](protocol/manifest.json), trường `split` cho biết ảnh thuộc tập nào và `used` cho biết ảnh có được sử dụng hay không.

| Tập | Số ảnh | Số khung bao | Số tên ảnh gốc | Số nhóm | Ảnh từ trạm bẫy ảnh đã nhận diện |
|---|---:|---:|---:|---:|---:|
| Huấn luyện 100% | 3.111 | 6.140 | 627 | 349 | 470 |
| Huấn luyện 50% | 1.556 | 3.129 | 318 | 207 | 470 |
| Huấn luyện 25% | 778 | 1.405 | 170 | 151 | 0 |
| Validation | 134 | 256 | 134 | 127 | 0 |
| Kiểm thử | 134 | 265 | 134 | 122 | 0 |

Nhóm dự án giữ các nhóm ảnh đã xác định, gộp ảnh có cùng phần tên trước hậu tố Roboflow và đưa toàn bộ ảnh của trạm đã nhận diện vào tập huấn luyện. Khi rà các nhóm còn lại bằng hệ số tương quan giữa ảnh xám thu nhỏ, có xét cả ảnh lật ngang, nhóm gộp thêm một cặp nhóm ở ngưỡng 0,95. Do thiếu mã trạm và mã phiên chụp, các khung hình cùng phiên nhưng khác nhau nhiều về hình ảnh vẫn có thể bị bỏ sót.

Tập validation và tập kiểm thử mỗi tập chiếm khoảng 15% số tên ảnh gốc, mỗi tên chỉ giữ một ảnh. Khi có nhiều lựa chọn, nhóm ưu tiên ảnh thuộc tập validation hoặc kiểm thử của bản xuất ban đầu vì dữ liệu không ghi rõ từng ảnh đã qua tăng cường hay chưa.

Ba mức huấn luyện lồng nhau theo thứ tự 25% ⊂ 50% ⊂ 100%. Việc lấy mẫu giữ nguyên từng nhóm và dùng seed `42`. Cả ba mức dùng cùng tập validation và tập kiểm thử. Khi so sánh mức 25% với 50%, cần lưu ý rằng cả 470 ảnh của trạm bẫy ảnh chỉ bắt đầu xuất hiện ở mức 50%. Để đánh giá trên 912 ảnh độc lập, dùng [cấu hình đánh giá ngoài](hydrochoerus_hydrochaeris/external_eval.yaml) ở chế độ validation.

**Phiên bản nhãn.** Kết quả chính dùng ZIP ở commit `b745b53`. Commit `6281d38` chỉ thay nhãn của ảnh test 16. [Bảng 13](../experiment/repeat/label16_comparison.csv) đối chiếu hai phiên bản với cùng checkpoint và ngưỡng. Trung vị diện tích khung theo giao thức seed 42 là 11,0% trên train 100%, 15,4% trên test và 19,9% trên bộ ngoài.

## Bộ dữ liệu chính ban đầu

Bản xuất FCU Capybara v1 trên Roboflow có **4.525 ảnh JPEG và 8.920 khung bao** theo định dạng YOLO. Theo ghi chú của bản xuất, ảnh được tự động chỉnh hướng, kéo giãn về 256 × 256 điểm ảnh và tăng cường bằng cách thay đổi độ phơi sáng. Bộ dữ liệu dùng giấy phép CC BY 4.0. [Nguồn trên Roboflow](https://universe.roboflow.com/fcu-4rtty/capybara-laaqx/dataset/1) · Ghi chú xuất dữ liệu (`capybara/README.roboflow.txt` sau khi giải nén)

| Tập ban đầu | Số ảnh | Khung lớp `capybara` (mã 1) | Khung lớp `15` (mã 0) | Tổng số khung | Tệp nhãn rỗng |
|---|---:|---:|---:|---:|---:|
| Huấn luyện | 3.950 | 6.907 | 881 | 7.788 | 3 |
| Validation | 421 | 708 | 131 | 839 | 1 |
| Kiểm thử | 154 | 269 | 24 | 293 | 0 |
| **Tổng** | **4.525** | **7.884** | **1.036** | **8.920** | **4** |

Tất cả ảnh đều đọc được và có tệp nhãn tương ứng. Lần kiểm tra đầu phát hiện 145 cặp ảnh giống hệt từng byte trong tập huấn luyện. Khi đối chiếu tên tệp, hình dạng và vị trí khung bao cùng độ tương đồng của ảnh, có 132 ảnh trong tập validation và 40 ảnh kiểm thử nghi là biến thể của ảnh huấn luyện. Kiểm tra bằng mắt xác nhận có phiên bản ảnh xám nằm khác tập với ảnh màu và có các khung hình bẫy ảnh gần như giống nhau mang tên tệp khác nhau.

## Quá trình chuẩn bị dữ liệu

1. **Gộp lớp.** Khi xem 30 ảnh mang nhãn `15`, nhóm nhận thấy các con vật trong khung có vẻ là chuột lang nước. Hai lớp `15` và `capybara` được gộp thành lớp `capybara` (mã 0). Bước này giữ nguyên tọa độ của cả 8.920 khung bao. Theo định dạng YOLO, mỗi dòng nhãn bắt đầu bằng mã lớp `0`. [Ví dụ về nhãn trước khi gộp](class-15-samples.png)
2. **Chia lại dữ liệu theo nhóm ảnh.** Nhóm đối chiếu phần tên gốc, mã băm và độ tương đồng trực quan để xếp các phiên bản của một ảnh và các khung hình bẫy ảnh gần giống nhau vào cùng tập. Lần chia đầu giữ một ảnh đại diện cho mỗi nhóm biến thể và chuyển 3.226 cặp ảnh–nhãn còn lại sang thư mục lưu riêng.
3. **Đưa các biến thể trở lại.** Nhóm đưa 3.081 cặp ảnh–nhãn về các tập đã phân và giữ một ảnh cho mỗi mã băm SHA-256. Có 145 bản sao giống hệt từng byte cùng nhãn tương ứng được lưu riêng.

## Bộ dữ liệu chính sau xử lý, trước lần chia ngày 30/11

Bảng này mô tả các thư mục trong [tệp nén của bộ dữ liệu chính đã xử lý](capybara.zip). [Kết quả kiểm tra ngày 28/11](dataset_check/README.md) minh họa trường hợp cùng một trạm bẫy ảnh xuất hiện ở nhiều tập. Để chạy thực nghiệm, dùng các danh sách ảnh ở mục đầu tài liệu.

| Tập | Số ảnh | Tỷ lệ | Số khung bao chuột lang nước | Tệp nhãn rỗng |
|---|---:|---:|---:|---:|
| Huấn luyện | 3.091 | 70,6% | 6.091 | 0 |
| Validation | 648 | 14,8% | 1.312 | 0 |
| Kiểm thử | 641 | 14,6% | 1.246 | 3 |
| **Tổng** | **4.380** | **100%** | **8.649** | **3** |

- Cấu hình dữ liệu sau xử lý (`capybara/data.yaml` sau khi giải nén) trỏ tới `data/capybara/train/images`, `data/capybara/valid/images` và `data/capybara/test/images`. Mỗi tập có thư mục `labels/` tương ứng.
- Bảng phân chia dữ liệu sau xử lý (`capybara/split_manifest.json` sau khi giải nén) ghi tập ban đầu, tập được phân và đường dẫn của từng cặp ảnh–nhãn. Các đường dẫn tính từ `data/capybara/`. Có thể tìm tên tệp trong mảng `files`. Giá trị `retained: true` đánh dấu ảnh được giữ ở lần chia này. Với bản sao đã tách, trường `duplicateOf` trỏ tới ảnh được giữ.
- Thư mục bản sao (`capybara/excluded_variants/` sau khi giải nén) chứa 145 cặp ảnh–nhãn đã tách. Tên thư mục con cho biết cặp đó thuộc tập nào trong bản xuất ban đầu.

Ở bước này, mỗi ảnh được giữ có một tệp nhãn, cả 4.380 ảnh có mã băm khác nhau và mỗi nhóm đã nhận diện chỉ thuộc một tập. Việc thiếu mã nguồn ảnh và mã chuỗi chụp khiến một số khung hình khác nhau về bề ngoài nhưng cùng phiên ghi hình có thể bị xếp vào các nhóm riêng. Đây là lý do cần rà lại theo trạm trước thực nghiệm ngày 30/11.

## Bộ dữ liệu đánh giá ngoài

Thư mục `data/hydrochoerus_hydrochaeris/` chứa bản xuất Roboflow v1 theo giấy phép CC BY 4.0. Ảnh nằm trong `train/images/`, nhãn tương ứng nằm trong `train/labels/`. Theo ghi chú xuất dữ liệu, ảnh được tự động chỉnh hướng và không áp dụng tăng cường dữ liệu. Nhóm chỉ đọc ảnh và nhãn trong quá trình kiểm tra. Ghi chú xuất dữ liệu (`hydrochoerus_hydrochaeris/README.roboflow.txt` sau khi giải nén) · [Nguồn trên Roboflow](https://universe.roboflow.com/jardim-botnico-ufjf-rcgb8/hydrochoerus-hydrochaeris/dataset/1) · [Tệp nén của bộ dữ liệu ngoài](hydrochoerus_hydrochaeris.zip)

| Chỉ tiêu | Giá trị |
|---|---:|
| Số ảnh JPEG / số tệp nhãn tương ứng | 912 / 912 |
| Tổng số khung bao | 1.061 |
| Lớp đối tượng | `capivara` (mã 0, chuột lang nước) |
| Ảnh có một khung bao | 797 |
| Ảnh có nhiều khung bao | 115 |
| Số khung bao nhiều nhất trên một ảnh | 4 |
| Tệp nhãn rỗng | 0 |
| Độ phân giải phổ biến nhất | 500 × 375 điểm ảnh (434 ảnh) |
| Diện tích khung bao trung vị | 19,9% diện tích ảnh |

Tất cả ảnh đều đọc được. Lần kiểm tra không phát hiện dòng nhãn sai định dạng, khung bao vượt biên, dòng nhãn trùng hay ảnh giống hệt từng byte. Trong bộ này, 29 ảnh có ảnh thu nhỏ gần giống với ít nhất một ảnh khác. Một số là cảnh bẫy ảnh lặp lại, nên các cảnh đó có thể ảnh hưởng nhiều hơn đến điểm đánh giá chung.

Khi đối chiếu với bộ dữ liệu chính sau xử lý, không tìm thấy ảnh giống hệt từng byte giữa hai bộ. Kiểm tra bằng mắt cho thấy ba cặp có ảnh thu nhỏ giống nhau nhất thực tế ghi lại các cảnh khác nhau. Cách rà này vẫn có thể bỏ sót ảnh đã cắt xén hoặc chỉnh sửa nhiều.

Bộ ngoài gồm ảnh ban ngày và ảnh hồng ngoại từ bẫy ảnh. Khung bao trung vị chiếm **19,9% diện tích ảnh**, so với **12,0%** trong tập huấn luyện chính ở lần kiểm tra ngày 28/11. Các khung nhỏ hơn 1/64 diện tích ảnh chiếm **2,5%** số khung của bộ ngoài và **7,9%** số khung của tập huấn luyện chính ở lần kiểm tra đó. Cả 912 ảnh ngoài đều có chuột lang nước được gán nhãn, nên bộ này chưa cho phép đo tỷ lệ báo nhầm trên các cảnh hoàn toàn vắng chuột lang nước.
