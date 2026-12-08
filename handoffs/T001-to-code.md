# T001 — Đối chiếu loss và tham số mặc định với Ultralytics 8.4.226

- **Trạng thái:** ACCEPTED (chủ dự án yêu cầu trong chat 09/12/2026; READY được duyệt 08/12/2026 23:57)
- **Từ:** Cowork (NHH) → **Tới:** Claude Code (Sonnet)
- **Dự án:** Capybara Detection (CS231), thư mục gốc repo `SaveCapy`
- **Hạn:** 09/12/2026 (để đóng §2 của `NHH_Checklist.md` trước 11/12)
- **Báo cáo trả về:** `reports/T001-report.md`

## Mục tiêu
Kiểm chứng từng khẳng định kỹ thuật về loss, gán nhãn và hậu xử lý trong `docs/03_phuong_phap.md` với **mã nguồn Ultralytics đúng phiên bản BDGB đã chạy (8.4.226)**. Tài liệu hiện được đối chiếu với nhánh `main` ngày 27/11, chưa chắc khớp phiên bản này.

## Bối cảnh
- Phiên bản thực nghiệm: Python 3.12, torch 2.11.0+cu128, ultralytics **8.4.226** (xem `experiment/YOLOv8/environment.json`, `requirements-lock.txt` trên nhánh `origin/experiments_and_results`, chưa merge vào `main`).
- Mô hình: YOLOv8s (`yolov8s.pt`) và RT-DETR-L (`rtdetr-l.pt`), cấu hình ở `experiment/*/config.json`.
- Phân công: NHH viết lý thuyết; BDGB chạy thực nghiệm. Claude Code **không** chạy huấn luyện hay đánh giá.

## Phạm vi (cần kiểm chứng, mỗi mục kèm file và số dòng)
**YOLOv8**
1. Trọng số loss `box`, `cls`, `dfl` mặc định (tài liệu ghi 7.5, 0.5, 1.5).
2. TaskAlignedAssigner: `alpha`, `beta` (ghi 0.5, 6.0) và **`topk`** (tài liệu chưa biết).
3. Số bin DFL (`reg_max`), dạng công thức DFL, loss box (CIoU), loss cls (BCE).
4. NMS: IoU mặc định khi val (ghi 0.7), conf 0.25 khi predict và 0.001 khi val, `max_det` (ghi 300).

**RT-DETR-L**
5. Chi phí Hungarian: hệ số cls, L1, GIoU (ghi 2, 5, 2) và dạng chi phí phân loại.
6. Hệ số loss cls, L1, GIoU (ghi 1, 5, 2); loss phân loại có dùng VFL không (`use_vfl`), giá trị `alpha`, `gamma` (ghi 0.25, 1.5 so với paper 0.75, 2.0).
7. Số query (ghi 300), số lớp decoder (ghi 6), có NMS không, có tính loss phụ (auxiliary), denoising và output encoder không.
8. Cấu hình kiến trúc `rtdetr-l.yaml`: backbone (HGNetv2), AIFI, CCFF.

**Chung**
9. Ghi giá trị mặc định có bị ghi đè bởi `config.json` của BDGB hay không (lr0, optimizer, imgsz, amp...).

## Ràng buộc
- **Chỉ đọc repo.** Không sửa `docs/`, `data/`, `experiment/`, `CLAUDE.md` hay `.claude/`.
- Chỉ được tạo `reports/T001-report.md`. Không commit, không push.
- Không cài vào môi trường hệ thống; dùng venv tạm **bên ngoài repo**, hoặc đọc mã nguồn tag `v8.4.226` từ GitHub `ultralytics/ultralytics`.
- Nguồn bắt buộc là mã nguồn đúng phiên bản. Tài liệu hoặc bộ nhớ không thay thế được mã.
- Không tự sửa kết luận lý thuyết trong `docs/03_phuong_phap.md`; chỉ báo chênh lệch. Nếu mã mâu thuẫn với tài liệu, dừng mục đó và nêu rõ.

## Tiêu chí nghiệm thu
- [ ] Bảng 9 mục: **giá trị trong tài liệu | giá trị trong mã 8.4.226 | file:dòng | kết luận (khớp / lệch / không xác định)**
- [ ] Mỗi mục "lệch" kèm đề xuất câu sửa cho `docs/03_phuong_phap.md`
- [ ] Ghi rõ cách lấy mã (pip, tag nào, commit nào) và xác nhận số phiên bản là 8.4.226
- [ ] Phần "Chưa kiểm chứng được" liệt kê rõ những gì không xác minh và lý do
- [ ] Không có file nào ngoài `reports/T001-report.md` bị thay đổi (`git status` sạch)

## Cách kiểm tra (Cowork sẽ làm sau khi nhận báo cáo)
Chọn ngẫu nhiên ít nhất 3 dòng trong bảng, mở lại đúng file và dòng ở tag `v8.4.226` để xác minh. Mục nào không khớp thì trả về CHANGES REQUESTED.
