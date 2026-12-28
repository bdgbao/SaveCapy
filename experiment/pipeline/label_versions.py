"""The only test annotation changed between b745b53 and 6281d38."""
from pathlib import Path

IMAGE_16 = "16_jpg.rf.26fc95927cfa42bb155a7e4dfe211cc3"
ORIGINAL = "0 0.537109375 0.55859375 0.271484375 0.3046875"
CORRECTED = "0 0.626953125 0.568359375 0.45703125 0.29296875"


def label16_version(text):
    text = text.strip()
    if text == ORIGINAL:
        return "original"
    if text == CORRECTED:
        return "corrected"
    raise ValueError("Unrecognized FCU test annotation for image 16")


def test_annotation(root):
    listing = root / "data/protocol/test.txt"
    image, = [Path(line) for line in listing.read_text().splitlines() if Path(line).stem == IMAGE_16]
    return listing.parent / image.parent.parent / "labels" / (IMAGE_16 + ".txt")
