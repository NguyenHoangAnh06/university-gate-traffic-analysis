import json
import math
import urllib.request
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent
ITEMS = json.loads((OUT / "review_candidates.json").read_text(encoding="utf-8"))
FOCUS = {
    ("huce_001", 4884),
    ("huce_001", 18552),
    ("huce_003", 1694),
    ("hust_001", 5390),
    ("hust_003", 19740),
    ("ptit_002", 8358),
    ("ptit_002", 1838),
    ("vutm_001", 69066),
}


def get_frame(video, frame):
    url = f"http://127.0.0.1:8765/api/image/{video}/{frame}.jpg"
    request = urllib.request.Request(url, headers={"Cache-Control": "no-cache"})
    data = urllib.request.urlopen(request, timeout=60).read()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Image decode failed: {video} frame {frame}")
    return image


def fit(im, width, height):
    scale = min(width / im.shape[1], height / im.shape[0])
    size = (max(1, round(im.shape[1] * scale)), max(1, round(im.shape[0] * scale)))
    return cv2.resize(im, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)


def main():
    folder = OUT / "focus_frames"
    folder.mkdir(exist_ok=True)
    for item in ITEMS:
        if (item["video"], item["track_id"]) not in FOCUS:
            continue
        panels = []
        for frame, box in zip(item["frames"], item["boxes"]):
            im = get_frame(item["video"], frame)
            h, w = im.shape[:2]
            x1, y1, x2, y2 = map(float, box)
            cv2.rectangle(im, (round(x1), round(y1)), (round(x2), round(y2)), (0, 255, 60), 3)
            pad = max(120, round(max(x2 - x1, y2 - y1) * 5))
            xa, ya = max(0, int(x1) - pad), max(0, int(y1) - pad)
            xb, yb = min(w, math.ceil(x2) + pad), min(h, math.ceil(y2) + pad)
            crop = get_frame(item["video"], frame)[ya:yb, xa:xb].copy()
            cv2.rectangle(crop, (round(x1 - xa), round(y1 - ya)), (round(x2 - xa), round(y2 - ya)), (0, 255, 60), 3)
            full_panel = np.full((320, 480, 3), 30, np.uint8)
            full = fit(im, 470, 280)
            full_panel[28 + (280 - full.shape[0]) // 2 : 28 + (280 - full.shape[0]) // 2 + full.shape[0], (480 - full.shape[1]) // 2 : (480 - full.shape[1]) // 2 + full.shape[1]] = full
            cv2.putText(full_panel, f"{item['video']} f{frame} full", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1, cv2.LINE_AA)
            detail_panel = np.full((320, 480, 3), 30, np.uint8)
            detail = fit(crop, 470, 280)
            detail_panel[28 + (280 - detail.shape[0]) // 2 : 28 + (280 - detail.shape[0]) // 2 + detail.shape[0], (480 - detail.shape[1]) // 2 : (480 - detail.shape[1]) // 2 + detail.shape[1]] = detail
            cv2.putText(detail_panel, f"f{frame} box detail", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1, cv2.LINE_AA)
            panels.append(np.hstack((full_panel, detail_panel)))
        header = np.full((40, panels[0].shape[1], 3), 25, np.uint8)
        title = f"{item['video']} ID{item['track_id']} {item['class']} frames {item['frames']} boxes {item['boxes']}"
        cv2.putText(header, title[:170], (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        sheet = np.vstack([header, *panels])
        path = folder / f"{item['video']}_id{item['track_id']}.jpg"
        cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 97])
        print(path)


if __name__ == "__main__":
    main()
