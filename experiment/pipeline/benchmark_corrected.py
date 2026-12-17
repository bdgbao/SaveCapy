"""Time the corrected RT-DETR-L checkpoints using the original benchmark."""
import csv
import hashlib
from recheck import benchmark, RTDETR, root

folder = root / "experiment/RT-DETR"
out = folder / "corrected"


def load_corrected(spec):
    path = folder / "runs/corrected" / f"train_{spec[1]}/weights/best.pt"
    return RTDETR(str(path))


if __name__ == "__main__":
    with (out / "metrics.csv").open() as file:
        rows = list(csv.DictReader(file))
    specs = [("RT-DETR", pct, RTDETR) for pct in (25, 50, 100)]
    for _, pct, _ in specs:
        path = folder / "runs/corrected" / f"train_{pct}/weights/best.pt"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert {r["sha256"] for r in rows if int(r["percent"]) == pct} == {digest}
    benchmark(specs, load_corrected, out)
