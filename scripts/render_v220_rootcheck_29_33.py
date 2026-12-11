import json
from pathlib import Path

import cv2


PROJECT = Path(__file__).resolve().parents[1]
BATCH = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v220_batch1"
SOURCE = PROJECT / "review" / "tracker_all13" / "botsort_by_class_60_repaired_v219"
CANDIDATES = json.loads((BATCH / "review_candidates.json").read_text(encoding="utf-8"))
COLORS = {"person": (255, 180, 0), "car": (0, 0, 255), "motorcycle": (0, 165, 255), "bicycle": (255, 0, 255)}
tiles = []

for review_index in (29, 33):
    candidate = CANDIDATES[review_index - 1]
    video = candidate["video"]
    label_path = SOURCE / f"{video}.jsonl"
    frame_map = {}
    wanted = set(int(frame) for frame in candidate["frames"])
    with label_path.open(encoding="utf-8") as stream:
        for frame, line in enumerate(stream):
            if frame in wanted:
                frame_map[frame] = json.loads(line)
    for frame, box in zip(candidate["frames"], candidate["boxes"]):
        frame = int(frame)
        image_path = BATCH / "source_frames" / f"{video}_f{frame:04d}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        detections = frame_map[frame]["detections"]
        x1, y1, x2, y2 = box
        pad_x = max(120, int((x2 - x1) * 3))
        pad_y = max(120, int((y2 - y1) * 2))
        for row in detections:
            if row.get("track_id") == candidate["track_id"]:
                continue
            other = row["xyxy"]
            iw = max(0, min(x2, other[2]) - max(x1, other[0]))
            ih = max(0, min(y2, other[3]) - max(y1, other[1]))
            inter = iw * ih
            c_area = max(1, (x2 - x1) * (y2 - y1))
            if inter / c_area >= 0.2:
                cv2.rectangle(image, (int(other[0]), int(other[1])), (int(other[2]), int(other[3])), COLORS.get(row["class"], (255, 255, 255)), 2)
                cv2.putText(image, f'{row["class"]} ID{row.get("track_id")}', (int(other[0]), max(20, int(other[1]) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS.get(row["class"], (255, 255, 255)), 2)
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 4)
        cv2.putText(image, f'#{review_index} {candidate["class"]} ID{candidate["track_id"]} f{frame}', (int(x1), max(24, int(y1) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        height, width = image.shape[:2]
        left = max(0, int(x1 - pad_x))
        top = max(0, int(y1 - pad_y))
        right = min(width, int(x2 + pad_x))
        bottom = min(height, int(y2 + pad_y))
        crop = image[top:bottom, left:right]
        crop = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        tiles.append(crop)

target_h = max(tile.shape[0] for tile in tiles)
normalized = []
for tile in tiles:
    if tile.shape[0] != target_h:
        tile = cv2.resize(tile, (int(tile.shape[1] * target_h / tile.shape[0]), target_h))
    normalized.append(tile)
canvas = cv2.hconcat(normalized)
out = BATCH / "focus_tracks" / "rootcheck_29_33.jpg"
cv2.imwrite(str(out), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
print(out)
