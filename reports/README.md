# Báo cáo và slide CS231

| Tài liệu | Bản đọc | Mã nguồn |
|---|---|---|
| Báo cáo | [PDF](report/report.pdf) | [LaTeX](report/report.tex) |
| Slide | [PDF](slides/slides.pdf) | [Beamer](slides/slides.tex) |

## Chuẩn bị thuyết trình

- [Kịch bản và câu hỏi phản biện](slides/SPEAKER_NOTES.md) gồm lời thoại, hướng dẫn demo và bảng ôn nhanh.
- [Đối chiếu tiêu chí và hỏi đáp](slides/QA.md) chỉ ra các mục trong báo cáo và slide tương ứng với từng tiêu chí.

## Biên dịch hai PDF

Giữ nguyên cấu trúc thư mục khi biên dịch. [Hình 1](report/figures/input_output_real.png) và [mã vẽ sơ đồ](report/figures/detector-details.tex) nằm trong `report/figures/`. Slide dùng [hình minh họa riêng](slides/figures/) và logo trong `report/logo/`. Hai tài liệu còn dùng kết quả trong `data/` và `experiment/`.

Cài Tectonic và phông DejaVu hoặc dùng Tectonic với môi trường Windows có Matplotlib như [hướng dẫn](../README.md#demo). Chạy hai lệnh sau từ thư mục gốc của repo.

```powershell
tectonic reports/report/report.tex
tectonic reports/slides/slides.tex
```

Các hình đã có trong Git. Để dựng lại bảy biểu đồ (gồm Hình 7 và 8), hai bảng phân tích lỗi, Bảng 13 và lưới ảnh 632 của slide 23, xem [hướng dẫn thực nghiệm](../experiment/README.md). Sau khi giải nén FCU, lệnh `experiment/.venv/Scripts/python.exe reports/slides/make_figures.py` tạo hình minh họa đầu vào của slide 6. Biên dịch lại cả hai PDF sau khi cập nhật các hình dùng chung.
