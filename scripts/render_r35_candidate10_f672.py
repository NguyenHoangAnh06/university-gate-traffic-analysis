"""Render the previously missing VUTM002 R35 frame with both reviewed person boxes."""

from pathlib import Path

import cv2


PROJECT = Path(__file__).resolve().parents[1]
FOLDER = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "internal_gap_visual_review_v257_round35"
SOURCE = FOLDER / "source_frames" / "vutm_002_f0672.jpg"
FULL = FOLDER / "vutm_002_f0672_candidate10_overlay.jpg"
CROP = FOLDER / "vutm_002_f0672_candidate10_crop.jpg"
BOXES = [
    ("old ID24552", [389.0, 584.0, 429.0, 632.0], (50, 240, 50)),
    ("alt ID12360", [388.2, 584.0, 429.2, 688.0], (0, 165, 255)),
]


def main():
    image = cv2.imread(str(SOURCE))
    if image is None or image.shape[:2] != (1080, 1920):
        raise RuntimeError(f"Missing or unexpected source image: {SOURCE}")
    canvas = image.copy()
    for label, box, color in BOXES:
        x1, y1, x2, y2 = map(lambda value: int(round(value)), box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        cv2.putText(canvas, label, (x1, max(28, y1 - 9)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    if not cv2.imwrite(str(FULL), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise RuntimeError(f"Unable to write {FULL}")
    crop = canvas[540:735, 320:500]
    crop = cv2.resize(crop, (900, 975), interpolation=cv2.INTER_CUBIC)
    if not cv2.imwrite(str(CROP), crop, [cv2.IMWRITE_JPEG_QUALITY, 97]):
        raise RuntimeError(f"Unable to write {CROP}")
    print(FULL)
    print(CROP)


if __name__ == "__main__":
    main()
