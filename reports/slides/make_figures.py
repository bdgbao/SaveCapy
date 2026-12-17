"""Rebuild the illustration and the two demo crops used by the slides."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/slides/figures"
PROTOCOL = ROOT / "data/protocol"
IMAGES = {Path(line).name.split(".")[0]: (PROTOCOL / line).resolve()
          for line in (PROTOCOL / "test.txt").read_text().splitlines()}


def labels(name):
    image = IMAGES[name]
    path = image.parent.parent / "labels" / (image.stem + ".txt")
    return path.read_text().strip().splitlines()


def draw(ax, name, lab):
    im = Image.open(IMAGES[name]).convert("RGB")
    ax.imshow(im)
    if lab:
        for ln in labels(name):
            _, cx, cy, w, h = map(float, ln.split())
            W, H = im.size
            ax.add_patch(plt.Rectangle(((cx - w / 2) * W, (cy - h / 2) * H), w * W, h * H,
                                       fill=False, ec="#e8202a", lw=2.5))
    ax.axis("off")


fig, axs = plt.subplots(1, 4, figsize=(9.5, 3.0), gridspec_kw={"wspace": 0.22})
for i, (name, cap) in enumerate([("555_jpg", "Sparse group, partly occluded\n(1 adult + 3 juveniles)"),
                                 ("547_jpg", "Dense herd, heavy occlusion\n(grayscale image)")]):
    draw(axs[2 * i], name, False)
    draw(axs[2 * i + 1], name, True)
    axs[2 * i].set_title("Input image I", fontsize=10, fontweight="bold")
    n = len(labels(name))
    axs[2 * i + 1].set_title(f"Output: {n} boxes (ground truth)", fontsize=10, fontweight="bold")
    axs[2 * i].text(0.5, -0.06, cap, transform=axs[2 * i].transAxes, ha="center", va="top", fontsize=8)
fig.text(0.5, 0.01, "Red boxes are ground-truth labels, not model predictions. Source: FCU Capybara v1 "
         "(Roboflow Universe, fcu-4rtty/capybara-laaqx), CC BY 4.0; images stretched to 256x256.",
         ha="center", fontsize=6.5, color="#555")
fig.canvas.draw()
for i in (0, 2):
    a, b = axs[i].get_position(), axs[i + 1].get_position()
    fig.text((a.x1 + b.x0) / 2, (a.y0 + a.y1) / 2, "→", fontsize=24, ha="center", va="center", color="#333")
fig.savefig(OUT / "fig_io.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---- Demo crops (remove the Vietnamese tool bar of the GUI) -------------------------------
for src, dst in [("demo_632_yolo.png", "demo_yolo.png"), ("demo_632_rtdetr.png", "demo_rtdetr.png")]:
    im = Image.open(ROOT / "experiment/repeat" / src).crop((180, 72, 740, 632))
    im.save(OUT / dst)
