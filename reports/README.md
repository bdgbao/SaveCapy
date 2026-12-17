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

Các hình đã có trong Git. Để tạo lại biểu đồ thực nghiệm, xem [hướng dẫn](../experiment/README.md). Để dựng lại hình minh họa đầu vào và các ảnh demo cũ sau khi giải nén FCU, chạy `experiment/.venv/Scripts/python.exe reports/slides/make_figures.py`.
