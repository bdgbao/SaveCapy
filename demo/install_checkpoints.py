"""Install only the six verified weights, leaving local code and metrics intact."""
import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def install():
    with (ROOT / "experiment/repeat/metrics.csv").open(newline="") as stream:
        rows = {(r["model"], int(r["percent"])): r for r in csv.DictReader(stream)
                if r["dataset"] == "validation"}
    pending = []
    with ZipFile(HERE / "SaveCapy-checkpoints.zip") as archive:
        for model in ("YOLOv8", "RT-DETR"):
            for pct in (25, 50, 100):
                row = rows[model, pct]
                name = f"experiment/{model}/runs/repeat/train_{pct}/weights/best.pt"
                path = ROOT / name
                if hashlib.sha256(archive.read(name)).hexdigest() != row["sha256"]:
                    raise ValueError(f"SHA-256 mismatch in archive: {name}")
                if path.exists():
                    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                        raise FileExistsError(f"Preserving different local weights: {name}")
                else:
                    pending.append(name)
        for name in pending:
            target = ROOT / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(archive.read(name))
    print(f"Verified 6 checkpoints. Installed {len(pending)} new files.")


if __name__ == "__main__":
    install()
