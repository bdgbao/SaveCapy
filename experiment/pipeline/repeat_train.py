"""Repeat the original YOLO and corrected RT-DETR protocol in isolated directories."""
import csv
import ctypes
import json
import subprocess
import threading
from datetime import datetime
from pathlib import Path

exp = Path(__file__).resolve().parents[1]
out = exp / "repeat"
out.mkdir(exist_ok=True)


def monitor(filename="telemetry.csv"):
    with (out / filename).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time","AC","power_W","temp_C","gpu_pct","sm_MHz"])
        while True:
            state = ctypes.create_string_buffer(12)
            ok = ctypes.windll.kernel32.GetSystemPowerStatus(state)
            gpu = subprocess.check_output(["nvidia-smi","--query-gpu=power.draw,temperature.gpu,utilization.gpu,clocks.sm","--format=csv,noheader,nounits"], text=True)
            writer.writerow([datetime.now().isoformat(), state.raw[0] if ok else -1, *gpu.strip().split(", ")])
            stream.flush()
            threading.Event().wait(15)


def train():
    from ultralytics import YOLO, RTDETR
    for name, cls in (("YOLOv8", YOLO), ("RT-DETR", RTDETR)):
        folder = exp / name
        config = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
        config["train"]["warmup_bias_lr"] = .0001 if name == "RT-DETR" else .1
        for pct in (25, 50, 100):
            dest = folder / "runs/repeat" / f"train_{pct}"
            if dest.exists():
                raise FileExistsError(dest)
            model = cls(str(folder / "weights" / config["weights"]))
            model.train(data=str(exp.parent / "data/protocol" / f"primary_{pct}.yaml"),
                        project=str(dest.parent), name=dest.name, **config["train"])
            del model


if __name__ == "__main__":
    threading.Thread(target=monitor, daemon=True).start()
    train()
