# Báo cáo và slide CS231

| Tài liệu | Bản đọc | Mã nguồn |
|---|---|---|
| Báo cáo | [PDF](report/report.pdf) | [LaTeX](report/report.tex) |
| Slide | [PDF](slides/slides.pdf) | [Beamer](slides/slides.tex) |

Giữ cấu trúc thư mục khi biên dịch vì tài liệu dùng hình từ docs/ và experiment/. Cài phông DejaVu hoặc dùng môi trường Windows có Matplotlib như [hướng dẫn](../README.md#demo). Từ thư mục gốc chạy

```powershell
tectonic reports/report/report.tex
tectonic reports/slides/slides.tex
```

Các hình đã có trong Git. Để dựng lại bảy biểu đồ (gồm Hình 7 và 8), hai bảng phân tích lỗi, Bảng 13 và lưới ảnh 632 của slide 23, xem [hướng dẫn thực nghiệm](../experiment/README.md). Sau khi giải nén FCU, lệnh `experiment/.venv/Scripts/python.exe reports/slides/make_figures.py` tạo hình minh họa đầu vào của slide 6. Biên dịch lại cả hai PDF sau khi cập nhật các hình dùng chung.
