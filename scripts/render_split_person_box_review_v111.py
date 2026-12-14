from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
OUT = ROOT / "gap_redetection_review" / "split_person_box_v110_review"
OUT.mkdir(parents=True, exist_ok=True)
source = ROOT / "gap_redetection_review" / "short_track_residuals_v110_review" / "neu_003_frame957_raw.png"
image = cv2.imread(str(source))
if image is None:
    raise FileNotFoundError(source)
x0, y0, x1, y1 = 300, 580, 470, 730
crop = image[y0:y1, x0:x1]
scale = 4
crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

def box_coords(box):
    a, b, c, d = box
    return (round((a-x0)*scale), round((b-y0)*scale)), (round((c-x0)*scale), round((d-y0)*scale))

def panel(title, boxes):
    im = crop.copy()
    for label, coords, color in boxes:
        p1, p2 = box_coords(coords)
        cv2.rectangle(im, p1, p2, color, 3)
        cv2.putText(im, label, (p1[0], max(24,p1[1]-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
    canvas = np.zeros((im.shape[0]+70, im.shape[1], 3), dtype=np.uint8)
    canvas[70:] = im
    cv2.putText(canvas, title, (15, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (245,245,245), 2, cv2.LINE_AA)
    return canvas

old = panel("V110 | split person detections", [
    ("ID 60276", [368.0,630.0,401.0,680.0], (255,150,30)),
    ("ID 60786", [367.5,616.0,398.5,646.0], (0,220,255)),
])
new = panel("V111 | merged box under ID 60276", [
    ("ID 60276", [367.5,616.0,401.0,680.0], (60,255,80)),
])
canvas = np.hstack([old, np.full((old.shape[0], 24, 3), 30, dtype=np.uint8), new])
out = OUT / "neu_003_frame957_before_after.jpg"
cv2.imwrite(str(out), canvas, [cv2.IMWRITE_JPEG_QUALITY, 96])
print(out)
