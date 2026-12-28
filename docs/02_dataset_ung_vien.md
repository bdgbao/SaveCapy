# Dataset ứng viên (tra cứu 27/11/2026)

> Tư liệu khảo sát trước khi chọn dữ liệu. Thí nghiệm chính dùng FCU Capybara v1 và chỉ đánh giá ngoài trên Hydrochoerus hydrochaeris v1. Xem [giao thức cuối cùng](05_dataset_va_do_do.md).

## Có sẵn bounding box
| Bộ | Ảnh | Lớp | License | Ghi chú |
|---|---|---|---|---|
| [caapybara](https://universe.roboflow.com/miguel-narbot-usp-br/caapybara) | 657 | capybara | CC BY 4.0 | Ứng viên train chính |
| [capybaras (project-arhky)](https://universe.roboflow.com/project-arhky/capybaras) | 211 | Capybara | CC BY 4.0 | Người đăng khác; ứng viên bổ sung hoặc giữ riêng |
| [capybara 913](https://universe.roboflow.com/miguel-narbot-usp-br/capybara-913) | 895 | "15", capybara | CC BY 4.0 | Bản v2 đã sinh thêm ảnh (train 1834 / valid 37 / test 49); không dùng split này; kiểm tra lớp "15" |
| [capybara and animals](https://universe.roboflow.com/miguel-narbot-usp-br/capybara-and-animals) | 1048 | 2 lớp | chưa xác nhận | Cần lọc lớp |
| [freds0/capybara_dataset](https://github.com/freds0/capybara_dataset) | 200 (180/20) | capybara | MIT (repo) | Box gán tay, Pascal VOC; ảnh lấy từ Google nên bản quyền ảnh gốc không rõ |

Ba bộ của cùng một người đăng (caapybara, 913, and animals) có khả năng trùng ảnh: **không cộng số ảnh** trước khi dedup.

## Cần tự gán nhãn
| Nguồn | Ghi chú |
|---|---|
| [iNaturalist Open Data](https://github.com/J87/inaturalist-open-data) | Ảnh quan sát tự nhiên, không dùng box có sẵn; license theo từng ảnh |

## Camera trap (chưa xác nhận có capybara)
| Bộ | Quy mô | License | Cần kiểm tra |
|---|---|---|---|
| [WCS Camera Traps](https://lila.science/datasets/wcscameratraps) | ~1,4 triệu ảnh; ~375.000 box | CDLA permissive | Có ảnh *Hydrochoerus* kèm box không (lọc file annotation) |
| [Orinoquía](https://lila.science/datasets/orinoquia-camera-traps/) | 104.782 ảnh, Colombia; zip 72 GB | CDLA permissive | Trang không nêu capybara và không nói rõ có box |

## Loại
- **Open Images:** danh sách lớp có box (V7) không có Capybara. Cần sửa ý này trong brainstorm.

## Ghép với thí nghiệm
| Thí nghiệm | Trong Task.md | Dữ liệu đề xuất |
|---|---|---|
| Train/validation, so sánh YOLOv8s và RT-DETR-L | Có | caapybara + các bộ Roboflow khác sau dedup |
| 25/50/100% dữ liệu train | Có | Tập con lồng nhau của train ở trên |
| Test sạch 100–200 ảnh | Chưa phân công | iNaturalist, gán tay; đa dạng điều kiện; dedup với train |
| Phân tích lỗi theo điều kiện | Một phần (lỗi FP/FN) | Gắn tag cho test: che khuất, đàn, con non, nước, đêm |
| Cross-dataset | Không | Train trên Roboflow, test trên freds0 (sau dedup) hoặc test iNaturalist |
| Ảnh bẫy / hồng ngoại | Không | WCS, nếu kiểm tra thấy đủ ảnh |
| Zero-shot | Loại | Nếu làm lại: dùng chung test sạch |

## Đề xuất
Dùng Roboflow để train/validation và test sạch từ iNaturalist. Khi đó test độc lập về nguồn hơn so với chia ngẫu nhiên một bộ cộng đồng; vẫn phải dedup.
