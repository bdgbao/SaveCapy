"""Rebuild experiment figures and paired error tables from archived measurements and FCU labels."""
import csv
import statistics
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pipeline.label_versions import IMAGE_16, ORIGINAL, CORRECTED, label16_version

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
MAIN = EXP / "experiments"
EXTRA = EXP / "beyond_analysis"
MODELS = {"YOLOv8": "YOLOv8s", "RT-DETR": "RT-DETR-L"}


def read(path):
    with (EXP / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


BLUE, ORANGE = "#4C72B0", "#DD8452"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})

metrics = read("repeat/metrics.csv")


def dataset(name):
    return {(MODELS[r["model"]], int(r["percent"])): r for r in metrics if r["dataset"] == name}


test = dataset("capybara")
ext = dataset("hydrochoerus_hydrochaeris")
FR = [25, 50, 100]


def bars(ax, df, col, title, ylim):
    w = 0.38
    for k, (mod, c) in enumerate([("YOLOv8s", BLUE), ("RT-DETR-L", ORANGE)]):
        vals = [float(df[mod, p][col]) for p in FR]
        x = np.arange(3) + (k - 0.5) * w
        ax.bar(x, vals, w, color=c, label=mod)
        for xi, v in zip(x, vals):
            ax.text(xi, v + (ylim[1] - ylim[0]) * 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(3), [f"{p}%" for p in FR])
    ax.set_xlabel("Training data used")
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=11)


# Training-time validation and standalone evaluation are separate measurements.
history = read("repeat/train_times.csv")
assert len(history) == 60
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.15), sharey=True)
for ax, pct in zip(axes, FR):
    for (model, label), color, marker in zip(MODELS.items(), [BLUE, "#C75C21"], ["o", "s"]):
        series = [r for r in history if r["model"] == model and int(r["percent"]) == pct]
        epochs = [int(r["epoch"]) for r in series]
        assert epochs == list(range(1, 11))
        values = [float(r["val_map50_95"]) for r in series]
        best = int(np.argmax(values))
        ax.plot(epochs, values, marker=marker, ms=4, lw=1.9, color=color, label=label)
        ax.scatter(epochs[best], values[best], s=115, facecolor="none", edgecolor=color, lw=1.5)
    ax.set(title=f"{pct}% training data", xlabel="Epoch", xticks=[1, 2, 4, 6, 8, 10],
           xlim=(.6, 10.5), ylim=(0, .55))
    ax.grid(axis="y", alpha=.24)
    ax.tick_params(labelsize=10)
axes[0].set_ylabel("Validation mAP50–95")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
fig.tight_layout(rect=[0, 0, 1, .90])
fig.savefig(EXP / "repeat/validation.png", dpi=220)
plt.close(fig)


# ---- Fig 2: test results --------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.9))
bars(axs[0], test, "map50", "mAP@0.5 (test, 134 images)", (0.76, 0.90))
bars(axs[1], test, "map50_95", "mAP@0.5:0.95 (test)", (0.44, 0.56))
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(MAIN / "01_fcu" / "fig_test.png", dpi=200)
plt.close(fig)

# ---- Fig 3: external results ----------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.9))
bars(axs[0], ext, "map50", "mAP@0.5 (external, 912 images)", (0.88, 0.98))
bars(axs[1], ext, "map50_95", "mAP@0.5:0.95 (external)", (0.62, 0.80))
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(MAIN / "02_external" / "fig_external.png", dpi=200)
plt.close(fig)

# ---- Fig 4: run-to-run repeatability (test mAP50) --------------------------------------
first = {("YOLOv8s", int(r["train_percent"])): float(r["mAP50"])
         for r in read("comparison.csv") if r["split"] == "test" and r["model"] == "YOLOv8"}
first.update({("RT-DETR-L", int(r["percent"])): float(r["map50"])
              for r in read("RT-DETR/corrected/metrics.csv") if r["dataset"] == "capybara"})

fig, ax = plt.subplots(figsize=(5.2, 3.3))
rows = [(mod, p) for p in FR for mod in ("YOLOv8s", "RT-DETR-L")]
for y, (mod, p) in enumerate(rows[::-1]):
    c = BLUE if mod == "YOLOv8s" else ORANGE
    a, b = first[mod, p], float(test[mod, p]["map50"])
    ax.plot([a, b], [y, y], color=c, lw=2, alpha=0.6)
    ax.scatter([a], [y], marker="D", s=45, facecolor="white", edgecolor=c, zorder=3, label="Run 1" if y == 0 else None)
    ax.scatter([b], [y], s=55, color=c, zorder=3, label="Run 2" if y == 0 else None)
ax.set_yticks(range(len(rows)), [f"{mod} / {p}%" for mod, p in rows[::-1]])
ax.legend(fontsize=8, loc="lower left", frameon=False)
ax.set_xlabel("Test mAP@0.5")
ax.set_xlim(0.79, 0.88)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(EXTRA / "01_repeatability" / "fig_repeat.png", dpi=200)
plt.close(fig)

# ---- Fig 5: where do the models miss? (run 2, 100% data, per-box CSV) -------------------
# Denominators come from the test labels. Image paths in the CSV use Windows separators.
edges = [0, .02, .10, .30, float("inf")]
labels = ["<2%", "2–10%", "10–30%", "≥30%"]
version = (EXP / "repeat/error_labels.txt").read_text().strip()
annotation = {"original": ORIGINAL, "corrected": CORRECTED}[version]
counts = {}
box_area = {}
with zipfile.ZipFile(ROOT / "data/capybara.zip") as zf:
    for line in (ROOT / "data/protocol/test.txt").read_text().splitlines():
        image = Path(line)
        lab = f"capybara/{image.parent.parent.name}/labels/{image.stem}.txt"
        text = zf.read(lab).decode()
        if image.stem == IMAGE_16:
            # The ZIP and the saved FN coordinates may come from different revisions.
            label16_version(text)
            text = annotation
        boxes = [row.split() for row in text.splitlines() if row.strip()]
        counts[image.stem] = len(boxes)
        for index, (_, _, _, w, h) in enumerate(boxes):
            box_area[image.stem, index] = float(w) * float(h)
areas = list(box_area.values())

def crowd(n):
    return 0 if n == 1 else 1 if n <= 3 else 2


def histogram(values):
    return np.histogram(values, bins=edges)[0]


tot_size = histogram(areas)
tot_crowd = np.bincount([crowd(n) for n in counts.values()], weights=list(counts.values()))
expected_sizes = {"original": [20, 80, 88, 77], "corrected": [20, 79, 89, 77]}
if len(counts) != 134 or IMAGE_16 not in counts or tot_size.tolist() != expected_sizes[version]:
    raise ValueError(f"Unexpected test set for {version} labels: {tot_size}")
errors = read("repeat/capybara_box_errors.csv")

# Use the label index in each image to compare the same animal across detectors.
def missed_boxes(model, pct):
    missed = {(Path(r["image"].replace("\\", "/")).stem, int(r["index"])) for r in errors
              if r["model"] == model and int(r["percent"]) == pct and r["error"] == "FN"}
    result = test[MODELS[model], pct]
    assert missed <= box_area.keys() and len(missed) == int(result["fn"])
    assert len(box_area) - len(missed) == int(result["tp"])
    return missed


with (EXP / "repeat/paired_detections.csv").open("w", newline="") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["percent", "both_detected", "rtdetr_only", "yolo_only", "both_missed"])
    for pct in FR:
        yolo, rt = [missed_boxes(model, pct) for model in ("YOLOv8", "RT-DETR")]
        writer.writerow([pct, len(box_area) - len(yolo | rt), len(yolo - rt), len(rt - yolo), len(yolo & rt)])

small = {key for key, area in box_area.items() if area < .02}
with (EXP / "repeat/small_boxes_100.csv").open("w", newline="") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["image", "total_boxes", "small_boxes", "yolo_small_fn", "rtdetr_small_fn"])
    yolo, rt = [missed_boxes(model, 100) for model in ("YOLOv8", "RT-DETR")]
    for stem in sorted({key[0] for key in small}):
        subset = {key for key in small if key[0] == stem}
        writer.writerow([stem, counts[stem], len(subset), len(yolo & subset), len(rt & subset)])

fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
x = np.arange(4)
for k, (mod, c) in enumerate([("YOLOv8s", BLUE), ("RT-DETR-L", ORANGE)]):
    misses = [r for r in errors if MODELS[r["model"]] == mod and r["percent"] == "100" and r["error"] == "FN"]
    assert len(misses) == int(test[mod, 100]["fn"])
    box_areas = [(float(r["x2"])-float(r["x1"]))*(float(r["y2"])-float(r["y1"]))/256**2 for r in misses]
    vals = 100 * histogram(box_areas) / tot_size
    axs[0].bar(x + (k - 0.5) * 0.38, vals, 0.38, color=c, label=mod)
    for xi, v in zip(x + (k - 0.5) * 0.38, vals):
        axs[0].text(xi, v + 1, f"{v:.1f}", ha="center", fontsize=8)
    groups = [crowd(counts[Path(r["image"].replace("\\", "/")).stem]) for r in misses]
    cv = 100 * np.bincount(groups, minlength=3) / tot_crowd
    xc = np.arange(3) + (k - 0.5) * 0.38
    axs[1].bar(xc, cv, 0.38, color=c)
    for xi, v in zip(xc, cv):
        axs[1].text(xi, v + 1, f"{v:.1f}", ha="center", fontsize=8)
axs[0].set_xticks(x, labels)
axs[0].set_xlabel("Box area (% of image)")
axs[0].set_ylabel("Missed ground-truth boxes (%)")
axs[0].set_title(f"By object size ({version} labels)", fontsize=11)
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=10)
axs[1].set_xticks(range(3), ["1", "2-3", "4+"])
axs[1].set_xlabel("Capybaras in the image")
axs[1].set_title("By crowding", fontsize=11)
axs[0].set_ylim(0, 105)
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(EXTRA / "02_errors" / "fig_errors.png", dpi=200)
plt.close(fig)

# ---- Fig 6: cost -----------------------------------------------------------------------
timings = read("repeat/latency_raw.csv")
fig, axes = plt.subplots(1, 2, figsize=(8, 2.7))
for ax, field, title in zip(axes, ("inference", "wall"), ("Inference", "Full predict call")):
    values = []
    for name in MODELS:
        observations = [float(r[field]) for r in timings if r["model"] == name]
        assert len(observations) == 600
        values.append(statistics.median(observations))
    bars_cost = ax.bar(list(MODELS.values()), values, color=[BLUE, ORANGE], width=.58)
    ax.bar_label(bars_cost, fmt="%.1f", padding=3)
    ax.set_ylim(0, max(values)*1.25)
    ax.set_ylabel("Median ms/image")
    ax.set_title(title)
fig.tight_layout()
fig.savefig(MAIN / "03_cost/fig_cost.png", dpi=200)
plt.close(fig)

# Report Figure 8. Run 1 uses the corrected RT-DETR warmup configuration.
prior = {("YOLOv8s", int(r["train_percent"]), r["split"]):
         (float(r["mAP50"]), float(r["mAP50_95"]))
         for r in read("comparison.csv") if r["model"] == "YOLOv8"}
splits = {"capybara": "test", "hydrochoerus_hydrochaeris": "external"}
prior.update({("RT-DETR-L", int(r["percent"]), splits[r["dataset"]]):
              (float(r["map50"]), float(r["map50_95"]))
              for r in read("RT-DETR/corrected/metrics.csv") if r["dataset"] in splits})
fig, axes = plt.subplots(2, 2, figsize=(9, 5.4))
limits = [[(.76, .90), (.44, .56)], [(.88, .98), (.62, .80)]]
for i, (split, title, current) in enumerate([("test", "FCU", test), ("external", "Hydrochoerus", ext)]):
    for j, col in enumerate(("map50", "map50_95")):
        ax = axes[i, j]
        low, high = limits[i][j]
        ax.set(ylim=(low, high), xticks=range(3), xticklabels=["25%", "50%", "100%"])
        ax.set_title(f"{title} · {col.replace('map', 'mAP').replace('_', '–')}", fontsize=12, weight="bold")
        ax.tick_params(labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.18)
        for k, (model, color) in enumerate([("YOLOv8s", BLUE), ("RT-DETR-L", ORANGE)]):
            x = np.arange(3) + (k - .5) * .40
            values = [float(current[model, p][col]) for p in FR]
            ax.bar(x, values, .38, label=model, color=color)
            for xi, value in zip(x, values):
                ax.text(xi, low + (high-low)*.035, f"{value:.3f}".replace(".", ","),
                        ha="center", va="bottom", fontsize=9, color="white", weight="bold")
            ax.scatter(x, [prior[model, p, split][j] for p in FR], marker="D",
                       s=28, facecolor="white", edgecolor="#202936", zorder=3,
                       label="Lần 1" if k == 0 else None)
handles, names = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, names, loc="upper center", ncol=3, frameon=False, fontsize=11)
fig.tight_layout(rect=[0, 0, 1, .94])
fig.savefig(ROOT / "reports/report/chart_map.png", dpi=240)
plt.close(fig)
