# T001 — Đối chiếu loss và tham số mặc định với Ultralytics 8.4.226

- **Trạng thái:** ACCEPTED (chủ dự án yêu cầu trong chat 09/12/2026, sau khi REPORTED)
- **Kết quả:** COMPLETE (kiểm chứng tĩnh trên mã nguồn; không chạy huấn luyện hay đánh giá)
- **Từ:** Claude Code → **Tới:** Cowork (NHH)
- **Ngày:** 09/12/2026

## Tóm tắt

- Các trọng số loss, α/β của TAL, `reg_max`, hệ số Hungarian và loss của RT-DETR, 300 query, 6 lớp decoder **khớp** mã.
- `topk` của TaskAlignedAssigner = **10**.
- **Lệch 1 (mục 2):** box thật có cạnh nhỏ hơn 16 px được nới lên 16 px trước khi chọn điểm ứng viên; tài liệu chưa nói.
- **Lệch 2 (mục 4):** NMS IoU 0,7 chỉ áp dụng khi val. Khi predict mặc định là **0,5**.
- `config.json` ghi đè nhiều mặc định huấn luyện (mục 9), không ghi đè hệ số loss.

## Nguồn mã và phiên bản

| Nội dung | Giá trị |
|---|---|
| Cách lấy | `git clone --depth 1 --branch v8.4.226 https://github.com/ultralytics/ultralytics.git`, đặt trong thư mục tạm ngoài repo |
| Tag object | `5fe2d9df6404b4ae49f4bbb30af0d5bf52fade00` (annotated tag) |
| Commit | `af210dc17b1dc2cc2238611c56b4029d5e3ce3e3` (03/12/2026) |
| Phiên bản | `ultralytics/__init__.py:3` → `__version__ = "8.4.226"` |
| Đối chiếu với PyPI | `pip download ultralytics==8.4.226 --no-deps` (chỉ tải, không cài). 358 file `.py`/`.yaml` trong gói `ultralytics/` của wheel **giống** tag (đã bỏ qua khác biệt CRLF/LF) |
| SHA-256 wheel | `3007feb964ff755c7bcd76584d4595be6badaa9245498d9f24128bf15bce5f31` |
| Cấu hình thực nghiệm | `origin/experiments_and_results` @ `8687e71`; `environment.json` và `requirements-lock.txt` của cả hai mô hình ghi `ultralytics 8.4.226` |
| Tài liệu được đối chiếu | `docs/03_phuong_phap.md` tại `main` @ `dfadf0f` |

Đường dẫn trong các bảng dưới tính từ thư mục `ultralytics/` của tag, trừ khi ghi khác.

## Bảng đối chiếu 9 mục

| # | Giá trị trong tài liệu | Giá trị trong mã 8.4.226 | file:dòng | Kết luận |
|---|---|---|---|---|
| 1 | box 7.5, cls 0.5, dfl 1.5 | 7.5, 0.5, 1.5; nhân vào từng loss. `config.json` không ghi đè | `cfg/default.yaml:105-108`; `utils/loss.py:483-485` | **Khớp** |
| 2 | α=0.5, β=6.0; `topk` chưa biết; chỉ xét điểm trong box thật | α=0.5, β=6.0; **topk=10**, `topk2`=topk; u = CIoU chặn dưới 0; cạnh box < 16 px được nới thành 16 px khi chọn ứng viên | `utils/loss.py:359,382-389`; `nn/tasks.py:653`; `utils/tal.py:54,59,255,343-350` | **Lệch** (thiếu quy tắc box nhỏ; điền `topk`) |
| 3 | 16 bin; công thức DFL; CIoU; BCE | `reg_max`=16; DFL đúng dạng hai bin, trung bình 4 cạnh, trọng số t̂, chia T; box = CIoU có trọng số t̂, chia T; cls = BCE tổng, chia T; T = max(Σt̂, 1) | `nn/tasks.py:2067`; `utils/loss.py:105-116,141-149,462-468`; `utils/metrics.py:182-191` | **Khớp** |
| 4 | NMS IoU 0.7; conf 0.25 predict, 0.001 val; 300 box | IoU val **0.7**, IoU predict/export **0.5**; conf 0.25 / 0.001 (OBB 0.01); `max_det`=300 | `engine/validator.py:145-148`; `utils/__init__.py:978`; `engine/predictor.py:141,158-161`; `cfg/default.yaml:55-57` | **Lệch** (IoU predict) |
| 5 | Hệ số cls 2, L1 5, GIoU 2; chi phí cls dạng focal | `{"class": 2, "bbox": 5, "giou": 2}`; focal cost = pos − neg với α=0.25, **γ=2.0**; chi phí GIoU = 1 − GIoU | `models/utils/loss.py:68`; `models/utils/ops.py:48-49,109-128` | **Khớp** |
| 6 | Loss 1, 5, 2; VFL; α=0.25, γ=1.5 (paper 0.75, 2.0) | `{"class": 1, "bbox": 5, "giou": 2}`; `use_vfl=True`; α=0.25, γ=1.5 truyền vào VFL | `models/utils/loss.py:44-45,65-66,71-72,108-113`; `nn/tasks.py:1043` | **Khớp** với mã (vế "paper": không xác định) |
| 7 | 300 query; 6 lớp; không NMS; có aux, denoising, encoder output | `nq=300`, `ndl=6` (YAML không đổi); hậu xử lý là top-k + lọc conf, không NMS; `aux_loss=True`; denoising `nd=100`; output encoder ghép làm "lớp" đầu trong aux | `nn/modules/head.py:1594,1597,1603,1720-1742`; `models/rtdetr/val.py:140`; `models/rtdetr/predict.py:61-64`; `models/utils/loss.py:39,291-296,332-341`; `nn/tasks.py:1080-1081` | **Khớp** |
| 8 | HGNetv2; AIFI trên S5; CCFF (Ultralytics gọi CCFM) dùng RepC3; hợp nhất S3, S4, F5 | `HGStem`/`HGBlock`; một lớp `AIFI [1024, 8]` trên S5; nhánh top-down và bottom-up dùng `RepC3`; decoder nhận 3 mức. Tên "CCFM" có trong tài liệu kèm tag, không phải tên module trong mã | `cfg/models/rt-detr/rtdetr-l.yaml:13-27,30-31,34-53`; `docs/en/models/rtdetr.md:25` (gốc tag) | **Khớp** |
| 9 | (tài liệu 03 không nêu cấu hình huấn luyện) | Xem bảng "Mục 9" | `cfg/default.yaml`; `experiment/*/config.json`; `experiment/common.py:51-65` | **Không xác định** (không có khẳng định để đối chiếu) |

Số dòng `models/rtdetr/predict.py:61-64` là phần lọc `score > conf` và cắt `max_det` trong `postprocess`.

## Đề xuất câu sửa cho `docs/03_phuong_phap.md`

Chỉ là đề xuất; chưa sửa file nào.

### Mục 2 (§2.3, dòng 46)

Thay hai câu đầu bằng:

> Điểm ứng viên là điểm tham chiếu nằm trong box thật; khi chọn ứng viên, cạnh box nhỏ hơn 16 px (stride của P4, tính trên ảnh đầu vào) được nới thành 16 px quanh tâm. Lấy top-k theo $t$ với $k = 10$. Điểm được gán cho nhiều box thì giữ box có overlap lớn nhất.

Việc nới chỉ dùng để chọn ứng viên; box đích của loss vẫn là box gốc. Hệ quả: một điểm nằm ngoài box gốc vẫn có thể thành điểm dương, khi đó khoảng cách DFL về phía đó âm và bị chặn về 0 (`utils/loss.py:147`; `utils/tal.py:603-605`). Với `imgsz=256`, 16 px bằng 1/16 cạnh ảnh.

### Mục 4 (§2.5, dòng 89)

> Lọc theo confidence rồi NMS. Mặc định của Ultralytics 8.4.226: NMS IoU 0,7 khi validate và 0,5 khi predict; confidence 0,001 khi validate và 0,25 khi predict; tối đa 300 box.

**Ảnh hưởng đến thực nghiệm:**
- Phép đánh giá trong `experiment/common.py:63-65` không truyền `iou`, nên số liệu val/test của YOLOv8s dùng IoU 0,7.
- `experiment/examples.py:50` và `experiment/ranked_samples.py:65` gọi `predict` không truyền `iou`, nên ảnh minh họa của YOLOv8s dùng IoU **0,5**. Checkpoint không mang theo `iou`: khi nạp `.pt` chỉ giữ `imgsz`, `data`, `task`, `single_cls` (`engine/model.py:257,546,1169-1170`). Báo cáo cần ghi đúng giá trị này khi chú thích ảnh.

### Dòng 3 (ghi chú phiên bản, không thuộc bảng)

> Chi tiết cài đặt đối chiếu với mã Ultralytics 8.4.226 (tag `v8.4.226`, commit `af210dc`).

## Mục 9: mặc định và giá trị ghi đè

Hai file `config.json` có phần `train` giống nhau.

| Tham số | Mặc định (`default.yaml` dòng) | BDGB | Ghi đè? |
|---|---|---|---|
| `lr0` | 0.01 (96) | 0.0001 | Có |
| `optimizer` | auto (27) | AdamW | Có |
| `imgsz` | 640 (16) | 256 | Có |
| `amp` | True (36) | false | Có |
| `batch` | 16 (15) | 8 | Có |
| `epochs` | 100 (12) | 10 | Có |
| `warmup_epochs` | 3.0 (100) | 1 | Có |
| `close_mosaic` | 10 (34) | 0 | Có |
| `seed` | 0 (29) | 42 | Có |
| `deterministic` | True (30) | false | Có |
| `workers` | 8 (21) | 0 | Có |
| `device` | trống (20) | 0 | Có |
| `plots` | True (60) | true | Đặt lại bằng mặc định |
| `box`, `cls`, `dfl` | 7.5, 0.5, 1.5 (105-108) | không đặt | Không |
| `lrf`, `momentum`, `weight_decay` | 0.01, 0.937, 0.0005 (97-99) | không đặt | Không |
| `warmup_bias_lr`, `nbs`, `mosaic` | 0.1, 64, 1.0 (102, 116, 128) | không đặt | Không |
| `iou`, `max_det` | trống, 300 (56-57) | không đặt | Không |

Khi đánh giá (`common.py:63-65`): `imgsz=256`, `batch=1`, `half=False`, `conf=0.001`.

Hệ quả suy ra từ mã (chưa kiểm bằng log chạy):

- Optimizer không phải `auto` nên `lr0=0.0001` được dùng. Với `auto`, `lr0` sẽ bị bỏ qua (`engine/trainer.py:1232-1241`).
- Với AdamW, `momentum=0.937` là β1 (`engine/trainer.py:1260`).
- `accumulate = round(64/8) = 8`; `weight_decay` hiệu dụng vẫn 0.0005 (`engine/trainer.py:325-326`).
- **Đáng lưu ý:** `warmup_bias_lr=0.1` vẫn có hiệu lực. Trong epoch khởi động, learning rate của nhóm bias bắt đầu ở 0,1 rồi giảm về cỡ `lr0` (`engine/trainer.py:529-543`), gấp khoảng 1000 lần `lr0`.
- `close_mosaic=0` nên mosaic bật suốt 10 epoch.
- Lịch learning rate là tuyến tính vì `cos_lr=False` (`engine/trainer.py:272-275`).
- `box`, `cls`, `dfl` không tác động lên RT-DETR; hệ số của RT-DETR cố định trong `models/utils/loss.py:66-68`.

## Ghi chú thêm (không đổi kết luận)

Các điểm sau không mâu thuẫn tài liệu, NHH tự quyết định có bổ sung hay không.

| Chủ đề | Chi tiết | file:dòng |
|---|---|---|
| Loss YOLOv8 | Tổng loss còn được nhân với batch size | `utils/loss.py:512` |
| DFL | Khoảng cách đích tính theo đơn vị stride, chặn trong [0; 14,99] | `utils/loss.py:107,147` |
| CIoU | Hệ số $a$ tính trong `no_grad`; mẫu số có thêm `eps` | `utils/metrics.py:183,189-190` |
| γ của RT-DETR | Chi phí ghép cặp dùng γ=2.0, còn loss dùng γ=1.5. Nên tránh viết chung một γ | `models/utils/ops.py:49`; `models/utils/loss.py:44` |
| Hungarian | Tài liệu viết −2·GIoU, mã viết 2·(1−GIoU); chỉ khác hằng số nên cùng nghiệm | `models/utils/ops.py:121-128` |
| VFL | $q$ là IoU thường (không phải GIoU). Batch không có box thật thì dùng Focal Loss. Loss cls chia cho số cặp ghép | `models/utils/loss.py:108-113,253` |
| Denoising | Có cả loss auxiliary; chia theo số cặp denoising (số box × số nhóm) | `models/utils/loss.py:148-150,340` |
| AIFI | Trước AIFI, S5 qua conv 1×1 về 256 kênh; positional embedding sin-cos 2D được cộng vào Q và K. Công thức $Q=K=V$ ở §3.2 là dạng rút gọn | `rtdetr-l.yaml:30`; `nn/modules/transformer.py:114-115,208-211` |
| Tiền xử lý | RT-DETR kéo giãn ảnh về hình vuông; YOLOv8 giữ tỉ lệ (letterbox) | `models/rtdetr/val.py:38-55`; `data/base.py:349-361` |

## Chưa kiểm chứng được

| Nội dung | Lý do |
|---|---|
| α=0.75, γ=2.0 "theo paper RT-DETR" (dòng 153) | Ngoài phạm vi mã nguồn; chưa đọc paper. Mã chỉ cho thấy 0.75/2.0 là mặc định của lớp `VarifocalLoss` (`utils/loss.py:44`) và RT-DETR không dùng mặc định đó |
| *Uncertainty-minimal query selection*, công thức $U$ (dòng 117-121) | Là khẳng định về paper. Phần đã đọc của loss (`models/utils/loss.py`) không có số hạng $U$; chọn query là top-k theo điểm lớp (`nn/modules/head.py:1843`) |
| Giá trị thực lúc chạy (`args.yaml`, log optimizer) | `runs/` bị `.gitignore`, không có trong repo |
| Cấu hình nằm trong `yolov8s.pt`, `rtdetr-l.pt` (ví dụ `reg_max`, số query) | Không tải trọng số; kết luận dựa trên mặc định mã và YAML |
| Mã trên máy BDGB có bị sửa tại chỗ hay không | Chỉ có `environment.json` và `requirements-lock.txt` ghi số phiên bản |
| Kiến trúc YOLOv8s (§2.2) | Không thuộc 9 mục nên chưa đối chiếu đầy đủ; riêng hệ số 0,33 và 0,50 khớp `cfg/models/v8/yolov8.yaml:12` |
| "Có thể bớt số lớp khi suy luận" mà không huấn luyện lại (dòng 123) | Mã có `eval_idx` để dừng ở một lớp (`nn/modules/transformer.py:741,790-793`); không đo ảnh hưởng đến độ chính xác hay tốc độ |
| Tham số/FLOPs và AP COCO (§4) | Không thuộc 9 mục. Chú thích ở `cfg/models/v8/yolov8.yaml:12` ghi 28,8 GFLOPs, tài liệu ghi 28,6 G (dẫn nguồn [8]); chưa đo lại |

## Tiêu chí nghiệm thu

| Tiêu chí | Kết quả | Bằng chứng |
|---|---|---|
| Bảng 9 mục | PASS | "Bảng đối chiếu 9 mục" |
| Mỗi mục lệch có câu sửa | PASS | Mục 2 và 4 |
| Ghi cách lấy mã, tag, commit, phiên bản | PASS | "Nguồn mã và phiên bản" |
| Phần "Chưa kiểm chứng được" | PASS | Bảng ở trên |
| Không file nào ngoài báo cáo bị thay đổi | PASS (xem ghi chú) | `git status` chỉ có `handoffs/` (có từ trước) và `reports/` là mục mới chưa theo dõi |

Ghi chú: "`git status` sạch" không đạt theo nghĩa đen vì `handoffs/` đã chưa được theo dõi từ trước và báo cáo này cũng là file mới. Không file đang theo dõi nào bị sửa.

## Kiểm tra độc lập (reviewer)

Một subagent reviewer chỉ đọc đã mở lại các trích dẫn và 9 kết luận: không có trích dẫn sai, không có lỗi mức cao hoặc trung bình. Các góp ý nhỏ sau đã xử lý:

| Góp ý | Xử lý |
|---|---|
| Thiếu hệ quả của việc nới box nhỏ lên đích DFL | Đã thêm |
| Thiếu dòng cho giá trị 16 px và cho cách nạp tham số checkpoint | Đã thêm |
| Phần "Chưa kiểm chứng được" thiếu §2.2 và dòng 123 | Đã thêm |
| Điều kiện thừa ở ghi chú Hungarian | Đã bỏ |
| Báo cáo không theo sát hai mẫu PAW; trạng thái handoff vẫn là READY | Giữ nguyên, nêu ở phần dưới |

Các đoạn bổ sung sau review chưa được reviewer xem lại; tôi đã tự mở lại các dòng được trích mới.

## Khác biệt so với quy trình

- Không đổi trạng thái trong `handoffs/T001-to-code.md` (READY → IN PROGRESS) vì yêu cầu là chỉ đọc repo và chỉ tạo báo cáo này. Trạng thái REPORTED chỉ ghi ở đây.
- Gộp nội dung báo cáo trả về và báo cáo thực thi vào một file.
- Không commit, không push, không cài gói.

## Quyết định cần chủ dự án

1. Có sửa `docs/03_phuong_phap.md` theo hai đề xuất trên không.
2. Có hỏi BDGB về `warmup_bias_lr=0.1` không (chủ ý hay mặc định còn sót). Đây là vấn đề thực nghiệm, ngoài phạm vi T001.
