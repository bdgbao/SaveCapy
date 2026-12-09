"""Local single-image detection demo."""
import tkinter as tk
from tkinter import ttk, filedialog
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageOps, ImageTk
from detect_repeat import predict, records


def detect(image, name, pct):
    result = predict(name, pct, image)
    return Image.fromarray(result.plot()[:, :, ::-1]), len(result.boxes)


def show(image):
    panel.photo = ImageTk.PhotoImage(ImageOps.contain(image, (880, 560)))
    panel.configure(image=panel.photo)


def reset(event=None):
    if original is not None:
        show(original)
        save.configure(state="disabled")
        run.configure(state="normal")
        status.configure(text="Ảnh gốc · Nhấn Dự đoán để xem kết quả")


def choose():
    global original
    path = filedialog.askopenfilename(filetypes=[("Ảnh","*.jpg *.jpeg *.png *.webp *.bmp")])
    if path:
        try:
            with Image.open(path) as source:
                original = ImageOps.exif_transpose(source).convert("RGB")
            reset()
        except OSError as exc:
            status.configure(text=str(exc))


def start():
    name = ("YOLOv8","RT-DETR")[model.current()]
    pct = int(level.get()[:-1])
    threshold = float(records[name,pct]["threshold"])
    for item in (model,level,run,save,select):
        item.configure(state="disabled")
    status.configure(text="Đang xử lý…")
    future = pool.submit(detect,original,name,pct)
    window.after(80,finish,future,threshold)


def finish(future,threshold):
    global output
    if not future.done():
        window.after(80,finish,future,threshold)
        return
    for item in (model,level):
        item.configure(state="readonly")
    select.configure(state="normal")
    reset()
    try:
        output,count = future.result()
    except Exception as exc:
        status.configure(text=str(exc))
        return
    show(output)
    save.configure(state="normal")
    status.configure(text=f"{count} khung phát hiện  ·  Ngưỡng confidence {threshold:.4f}")


def export():
    path = filedialog.asksaveasfilename(defaultextension=".png",filetypes=[("PNG","*.png")])
    if path:
        try:
            output.save(path,format="PNG")
        except OSError as exc:
            status.configure(text=str(exc))


pool = ThreadPoolExecutor(max_workers=1)
original = None
window = tk.Tk()
window.title("SaveCapy · Phát hiện capybara")
bar = ttk.Frame(window,padding=14)
bar.pack(fill="x")
model = ttk.Combobox(bar,values=["YOLOv8s","RT-DETR-L"],width=14,state="readonly")
level = ttk.Combobox(bar,values=["25%","50%","100%"],width=7,state="readonly")
model.current(0)
level.current(2)
select = ttk.Button(bar,text="Chọn ảnh",command=choose)
run = ttk.Button(bar,text="Dự đoán",command=start,state="disabled")
save = ttk.Button(bar,text="Lưu PNG",command=export,state="disabled")
for item in (select,model,ttk.Label(bar,text="Dữ liệu train"),level,run,save):
    item.pack(side="left",padx=5)
for item in (model,level):
    item.bind("<<ComboboxSelected>>",reset)
panel = tk.Label(window,bg="#10282b")
panel.pack(fill="both",expand=True)
window.geometry("920x690")
status = ttk.Label(window,text="Chọn một ảnh để bắt đầu",padding=10,wraplength=870)
status.pack(side="bottom")
if __name__ == "__main__":
    window.mainloop()
