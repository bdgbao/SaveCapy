# Kiểm tra cách chia dữ liệu ban đầu ngày 28/11/2026

Các số liệu dưới đây mô tả bản dữ liệu tại commit `b745b53` trước khi nhóm chia lại theo trạm bẫy ảnh. Khi tái lập kết quả, dùng [các tập thực nghiệm ngày 30/11](../DATASET_SUMMARY.md) và [manifest với seed 42](../protocol/manifest.json).

**Cùng một trạm bẫy ảnh xuất hiện ở cả train, validation và test.** Các ảnh chụp liên tiếp có thể rất giống nhau dù không trùng từng byte.

## 1. Kiểm kê trước khi chia lại
| Split | Ảnh | Box | Nhãn rỗng | Tên ảnh gốc khác nhau | Ảnh của trạm camera* |
|---|---:|---:|---:|---:|---:|
| Train | 3.091 | 6.091 | 0 | 651 | 83 (2,7%) |
| Validation | 648 | 1.312 | 0 | 118 | 198 (30,6%) |
| Test | 641 | 1.246 | 3 | 126 | 189 (29,5%) |
| External | 912 | 1.061 | 0 | — | — |

\* Nhận diện theo tên file dạng `NNN_JPG_jpg`; đã xem mẫu 24 ảnh, tất cả cùng bối cảnh.

- Một lớp, ID 0; không có box ra ngoài ảnh, box kích thước 0, dòng nhãn trùng hay thiếu file nhãn.
- Không có ảnh trùng byte giữa các split, với external, hay trong tập đang dùng. 145 bản trùng đã tách (271 box).
- Train có 12 box cạnh nhỏ hơn 4 px, nên xem lại.

## 2. Vấn đề
### 2.1 Rò rỉ cùng cảnh (nghiêm trọng)
- Cùng cửa lồng, hàng cọc, đống mía; ngày chụp trên ảnh trùng nhau giữa các split.
- 27 cặp số file liên tiếp nằm ở hai split khác nhau (ví dụ 745 test, 746 train).
- Số ảnh có tương quan thumbnail (có xét lật) ≥ 0,97 với ảnh split khác: validation–train 50, test–train 21, test–validation 104.
- Manifest chỉ gộp theo ngưỡng 0,98 (hoặc 0,86 kèm so góc ảnh), nên "0 nhóm dùng chung" không loại trừ cùng trạm, cùng phiên chụp.
- Xem [ảnh cùng trạm](cam.png) và ba bảng đối chiếu ảnh giữa các tập [tt97](tt97.png), [vt95](vt95.png) và [tt92](tt92.png).

### 2.2 Biến thể trong validation/test
Trung bình khoảng 5 ảnh cho mỗi tên gốc. Số mẫu độc lập ít hơn nhiều so với số ảnh, ảnh nhiều biến thể có trọng số lớn hơn.

### 2.3 Khác
- Một nhóm trong train có 780 ảnh (khoảng 25% train): ảnh hưởng cách lấy tập con 25/50%.
- Nhóm đã kiểm tra [30 ảnh mẫu](../class-15-samples.png) trước khi gộp lớp `15` vào `capybara`. Nhóm chưa xác minh độc lập từng khung trong 1.036 khung của lớp này.
- Gần như không có ảnh âm (primary 3, external 0): không đo được báo động giả trên ảnh không có capybara.
- `data.yaml` của external trỏ `../valid/images`, `../test/images` không tồn tại; tên lớp `capivara`.
- Bản hiện tại cung cấp hai ZIP trong `data/`. Các đường dẫn đến ảnh sử dụng cấu trúc sau khi giải nén.
- Thống kê 28/11 ghi nhận trung vị 19,9% trên bộ ngoài và 12,0% ở tập huấn luyện cũ. Ở cách chia cuối, train là 11,0% và test là 15,4%.
- Khi xem [sáu cặp ảnh giống nhau nhất giữa hai bộ](ext.png) (r khoảng 0,90–0,91), nhóm nhận thấy mỗi cặp ghi lại hai cảnh khác nhau.

## 3. Cách chia dùng cho thực nghiệm

Nhóm đưa cả 470 ảnh của trạm vào train và giữ một ảnh cho mỗi tên gốc ở validation và test. Mỗi tập đánh giá nội bộ có 134 ảnh. Ba tập train lồng nhau theo nhóm ảnh. Tập 25% không chứa ảnh của trạm, còn hai tập 50% và 100% đều chứa đủ 470 ảnh.

Khi đánh giá trên 912 ảnh ngoài, dùng [cấu hình riêng](../hydrochoerus_hydrochaeris/external_eval.yaml). Xem [hướng dẫn tái lập](../../experiment/README.md) để chọn đúng phiên bản nhãn và chạy đánh giá.

## 4. Các nguồn đã khảo sát nhưng không dùng trong thực nghiệm

Trong đợt khảo sát ngày 27/11, nhóm đã xem xét [caapybara](https://universe.roboflow.com/miguel-narbot-usp-br/caapybara), [capybara 913](https://universe.roboflow.com/miguel-narbot-usp-br/capybara-913) và [capybara and animals](https://universe.roboflow.com/miguel-narbot-usp-br/capybara-and-animals). Ba bộ có cùng người đăng nên cần kiểm tra ảnh trùng trước khi gộp. Hai nguồn khác có sẵn bounding box là [capybaras](https://universe.roboflow.com/project-arhky/capybaras) và [freds0/capybara_dataset](https://github.com/freds0/capybara_dataset).

Nếu mở rộng đánh giá, ảnh từ [iNaturalist](https://github.com/J87/inaturalist-open-data) cần được kiểm tra giấy phép và gán nhãn. Với [WCS](https://lila.science/datasets/wcscameratraps) và [Orinoquía](https://lila.science/datasets/orinoquia-camera-traps/), nhóm chưa xác nhận có đủ ảnh capybara kèm bounding box.
