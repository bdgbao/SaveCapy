# Độ ổn định · Slide 20

So sánh mAP50 trên cùng tập FCU giữa [YOLOv8s lượt 1](../../comparison.csv), [RT-DETR-L lượt 1 đã sửa](../../RT-DETR/corrected/metrics.csv) và [lượt 2](../../repeat/metrics.csv). Hai lượt cùng seed có thể dao động tới 0,019. Hai lần chạy chưa đủ để ước lượng chắc chắn độ biến thiên. Xem thêm [đối chứng tốc độ học của bias khi bắt đầu warmup](../../recheck/RESULTS.md).

![Độ ổn định · Slide 20](fig_repeat.png)

[Tái lập từ thư mục gốc](../../README.md) bằng `experiment/.venv/Scripts/python.exe experiment/make_figures.py`.
