"""Single-image comparison of the six official SaveCapy checkpoints."""
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageTk

from detect_repeat import predict

MODELS = {"YOLOv8": "YOLOv8s", "RT-DETR": "RT-DETR-L"}
CONFIGS = [(name, pct) for name in MODELS for pct in (25, 50, 100)]
COLORS = {"YOLOv8": "#1756b3", "RT-DETR": "#007267"}
BG = "#eaf0f6"


@lru_cache(maxsize=32)
def font(size, bold=False):
    for family in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold
                   else ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            pass
    from matplotlib import font_manager
    return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)


def detect(image, key):
    result = predict(*key, image)
    return [(coords, score) for coords, score in zip(
        result.boxes.xyxy.tolist(), result.boxes.conf.tolist())]


def render(image, predictions, errors, size):
    """Scale boxes from original coordinates independently of display size."""
    w, h = size
    canvas = Image.new("RGB", size, BG)
    draw = ImageDraw.Draw(canvas)
    cw, ch = w // 3, h // 2
    fs = max(12, min(cw // 24, ch // 17, 26))
    gap = fs // 2
    header = fs * 2
    tile = ImageOps.contain(image, (cw - 2*gap, ch - header - 2*gap))
    sx, sy = tile.width / image.width, tile.height / image.height
    for i, key in enumerate(CONFIGS):
        name, pct = key
        left, top = cw * (i % 3) + gap, ch * (i // 3) + gap
        right = left + cw - 2*gap
        bottom = top + ch - 2*gap
        color = COLORS[name]
        draw.rectangle((left, top, right, bottom), fill="white")
        draw.rectangle((left, top, right, top+header), fill=color)
        draw.text((left+gap, top+fs), f"{MODELS[name]}  ·  {pct}%",
                  font=font(fs, True), fill="white", anchor="lm")
        if key in errors:
            note = "Lỗi"
        elif key in predictions:
            note = f"{len(predictions[key])} khung"
        else:
            note = "Đang chờ"
        draw.text((right-gap, top+fs), note, font=font(fs), fill="white", anchor="rm")
        x = left + (right-left-tile.width)//2
        y = top + header + (bottom-top-header-tile.height)//2
        if key not in predictions:
            draw.text(((left+right)//2, (top+bottom+header)//2),
                      "Không thể dự đoán" if key in errors else "…",
                      fill="#96332e" if key in errors else color, font=font(fs), anchor="mm")
            continue
        canvas.paste(tile, (x, y))
        for (x1, y1, x2, y2), score in predictions[key]:
            a, b = x + round(x1*sx), y + round(y1*sy)
            c, d = x + round(x2*sx), y + round(y2*sy)
            draw.rectangle((a, b, c, d), outline=color, width=max(2, fs//6))
            label = f"{score:.2f}"
            label_font = font(fs-1, True)
            width = int(draw.textlength(label, font=label_font)) + gap
            tx = min(a, right-width)
            ty = b-fs-gap if b-fs-gap >= y else min(b, bottom-fs-gap)
            draw.rectangle((tx, ty, tx+width, ty+fs+gap), fill=color)
            draw.text((tx+width//2, ty+(fs+gap)//2), label,
                      font=label_font, fill="white", anchor="mm")
    return canvas


class Demo:
    def __init__(self, root, pool):
        self.root, self.pool = root, pool
        self.image = None
        self.resize_job = None
        root.title("SaveCapy · So sánh phát hiện capybara")
        root.geometry(f"{min(1240, root.winfo_screenwidth()-60)}x{min(850, root.winfo_screenheight()-110)}")
        root.minsize(760, 500)
        bar = ttk.Frame(root, padding=10)
        bar.pack(fill="x")
        self.select = ttk.Button(bar, text="Chọn ảnh", command=self.choose)
        self.select.pack(side="left")
        self.save = ttk.Button(bar, text="Lưu bảng PNG", command=self.export, state="disabled")
        self.save.pack(side="right")
        ttk.Label(bar, text="Tỉ lệ dữ liệu train theo cột   ·   Số trên khung là confidence").pack(side="left", padx=14)
        self.status = ttk.Label(root, padding=8, text="Chọn một ảnh để tự động chạy cả 6 cấu hình.")
        self.status.pack(side="bottom", fill="x")
        self.panel = tk.Label(root, bg=BG, fg="#153254", bd=0, font=("Segoe UI", 15),
                              text="YOLOv8s   /   RT-DETR-L\n25%      50%      100%")
        self.panel.pack(fill="both", expand=True)
        self.panel.bind("<Configure>", self.resize)

    def resize(self, event):
        if self.resize_job:
            self.root.after_cancel(self.resize_job)
        self.resize_job = self.root.after(100, self.refresh)

    def refresh(self):
        self.resize_job = None
        if self.image is None:
            return
        size = (max(750, self.panel.winfo_width()), max(360, self.panel.winfo_height()))
        self.photo = ImageTk.PhotoImage(render(self.image, self.predictions, self.errors, size))
        self.panel.configure(image=self.photo, text="")

    def choose(self):
        path = filedialog.askopenfilename(filetypes=[("Ảnh", "*.jpg *.jpeg *.png *.webp *.bmp")])
        if not path:
            return
        try:
            with Image.open(path) as source:
                self.image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError) as exc:
            messagebox.showerror("Không mở được ảnh", str(exc))
            return
        self.path = Path(path)
        self.predictions, self.errors = {}, {}
        self.select.configure(state="disabled")
        self.save.configure(state="disabled")
        self.advance()

    def advance(self):
        self.refresh()
        n = len(self.predictions) + len(self.errors)
        if n == len(CONFIGS):
            self.select.configure(state="normal")
            if self.predictions:
                self.save.configure(state="normal")
            self.status.configure(text=f"{self.path.name}  ·  Thành công {len(self.predictions)}/6 cấu hình")
            if self.errors:
                messagebox.showwarning("Lỗi dự đoán", "\n".join(
                    f"{MODELS[m]} {p}% — {err}" for (m, p), err in self.errors.items()))
            return
        key = CONFIGS[n]
        self.status.configure(text=f"Đang chạy {n+1}/6  ·  {MODELS[key[0]]} {key[1]}%  ·  {self.path.name}")
        future = self.pool.submit(detect, self.image, key)
        self.root.after(50, self.finish, key, future)

    def finish(self, key, future):
        if not future.done():
            self.root.after(50, self.finish, key, future)
            return
        try:
            self.predictions[key] = future.result()
        except Exception as exc:
            self.errors[key] = str(exc)
        self.advance()

    def export(self):
        path = filedialog.asksaveasfilename(initialfile=f"{self.path.stem}_grid.png",
                                             defaultextension=".png", filetypes=[("PNG", "*.png")])
        if path:
            try:
                render(self.image, self.predictions, self.errors, (2400, 1600)).save(path, "PNG")
            except OSError as exc:
                messagebox.showerror("Không lưu được ảnh", str(exc))


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=1) as pool:
        window = tk.Tk()
        app = Demo(window, pool)
        window.mainloop()
