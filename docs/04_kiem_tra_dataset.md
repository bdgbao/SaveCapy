# Kiểm tra dataset — commit `b745b53` (kiểm tra 28/11/2026)

## Kết luận
Số liệu kiểm kê khớp, nhưng **split chưa dùng được để đánh giá**: cùng một trạm camera trap xuất hiện ở train, validation và test.

## 1. Số liệu đã đếm lại (khớp `data/DATASET_SUMMARY.md`)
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
- Bằng chứng: `docs/dataset_check/` (`cam.png`, `tt97.png`, `vt95.png`, `tt92.png`).

### 2.2 Biến thể trong validation/test
Trung bình khoảng 5 ảnh cho mỗi tên gốc. Số mẫu độc lập ít hơn nhiều so với số ảnh, ảnh nhiều biến thể có trọng số lớn hơn.

### 2.3 Khác
- Một nhóm trong train có 780 ảnh (khoảng 25% train): ảnh hưởng cách lấy tập con 25/50%.
- Gộp lớp `15` vào `capybara` mới dựa trên xem 30 trong 1.036 box.
- Gần như không có ảnh âm (primary 3, external 0): không đo được báo động giả trên ảnh không có capybara.
- `data.yaml` của external trỏ `../valid/images`, `../test/images` không tồn tại; tên lớp `capivara`.
- Summary dẫn tới ZIP gốc không có trong repo và tới thư mục `data/capybara/` trong khi repo chỉ có file zip.
- External: ảnh 500 px, primary bị kéo giãn 256×256; box trung vị 19,9% so với 12,0%. Cần nêu khi phân tích.
- External: 6 cặp giống nhất với primary (r khoảng 0,90–0,91) là cảnh khác nhau khi xem mắt.

## 3. Đề xuất cho BDGB (trước khi train)
1. Đưa **toàn bộ ảnh trạm camera vào một split** (đề xuất train), rồi bù validation/test bằng nhóm khác. Rà thêm các bối cảnh lặp khác.
2. Validation/test giữ **một ảnh cho mỗi tên gốc**, ưu tiên bản không tăng cường.
3. Tập con 25/50% lấy theo nhóm, lồng nhau, cố định seed; báo cáo số ảnh và số nhóm thực tế.
4. Tạo yaml riêng cho external (`val: train/images`, tên `capybara`).
5. Xem thêm mẫu box của lớp `15` cũ.
6. Cân nhắc thêm ảnh không có capybara vào test.

## Handoff cho BDGB
- Việc cần làm: mục 3, đề xuất 1–4 trước khi train; 5–6 nếu kịp.
- Sau khi chia lại: gửi NHH số ảnh, box, tên gốc, nhóm theo split và manifest mới.
- Script kiểm tra chưa đưa vào repo.

Ảnh trong `dataset_check/` ghép từ FCU Capybara v1 (https://universe.roboflow.com/fcu-4rtty/capybara-laaqx/dataset/1) và Hydrochoerus hydrochaeris v1 (https://universe.roboflow.com/jardim-botnico-ufjf-rcgb8/hydrochoerus-hydrochaeris/dataset/1), CC BY 4.0; đã đổi kích thước, ghép cặp và vẽ box.
