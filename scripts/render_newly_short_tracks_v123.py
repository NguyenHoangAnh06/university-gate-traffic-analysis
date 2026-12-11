"""Render 1–5 box tracklets newly shortened by the V123 nested-box review."""

import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
AUDIT_BEFORE = GAP / "short_track_audit_v122.json"
AUDIT_AFTER = GAP / "short_track_audit_v123.json"
LABELS = ROOT / "botsort_by_class_60_repaired_v123"
OUTPUT = GAP / "newly_short_tracks_v123_review"
CACHE = OUTPUT / "source_frames"
BASE_URL = "http://127.0.0.1:8774"
TILE_W, TILE_H = 480, 320


def fetch(video, frame):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{video}_{frame:05d}.jpg"
    if not path.exists():
        with urllib.request.urlopen(f"{BASE_URL}/api/image/{video}/{frame}.jpg", timeout=60) as response:
            path.write_bytes(response.read())
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Could not decode source frame {path}")
    return image


def main():
    before = json.loads(AUDIT_BEFORE.read_text(encoding="utf-8"))["videos"]
    after = json.loads(AUDIT_AFTER.read_text(encoding="utf-8"))["videos"]
    decision = json.loads((GAP / "nested_same_class_track_pairs_v122_review_decision.json").read_text(encoding="utf-8"))
    keepers = {(x["video"], x["drop_track_id"]): x["keep_track_id"] for x in decision["reviewed_pairs"]}
    new_tracks = []
    for video, info in after.items():
        old_ids = {row["track_id"] for row in before[video]["short_tracks"]}
        new_tracks.extend(
            {"video": video, **row}
            for row in info["short_tracks"] if row["track_id"] not in old_ids
        )
    labels = {}
    tiles = []
    for target in new_tracks:
        video = target["video"]
        if video not in labels:
            labels[video] = []
            with (LABELS / f"{video}.jsonl").open(encoding="utf-8") as stream:
                for frame_index, line in enumerate(stream):
                    record = json.loads(line)
                    if int(record["canonical_frame_index"]) != frame_index:
                        raise AssertionError(f"Noncanonical frame at {video}:{frame_index}")
                    labels[video].append(record["detections"])
        for frame in target["frames"]:
            image = fetch(video, frame)
            rows = labels[video][frame]
            row = next(r for r in rows if r.get("track_id") == target["track_id"])
            keeper_id = keepers.get((video, target["track_id"]))
            x1, y1, x2, y2 = row["xyxy"]
            margin = max(100, int(max(x2 - x1, y2 - y1) * 1.8))
            left, top = max(0, int(x1 - margin)), max(0, int(y1 - margin))
            right, bottom = min(image.shape[1], int(x2 + margin)), min(image.shape[0], int(y2 + margin))
            crop = image[top:bottom, left:right].copy()
            for det in rows:
                linked_to_pair = any(det.get(field) in {target["track_id"], keeper_id}
                                     for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"))
                if det.get("track_id") not in {target["track_id"], keeper_id} and not linked_to_pair:
                    continue
                box = [int(round(v)) for v in det["xyxy"]]
                color = ((0, 0, 255) if det.get("track_id") == target["track_id"]
                         else (50, 240, 50) if det.get("track_id") == keeper_id
                         else (255, 180, 30))
                a, b, c, d = box
                cv2.rectangle(crop, (a - left, b - top), (c - left, d - top), color, 2)
                label = f"{det.get('class')} ID {det.get('track_id')}" if det.get("track_id") is not None else str(det.get("class"))
                cv2.putText(crop, label, (max(0, a - left), max(12, b - top - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
            scale = min((TILE_W - 12) / max(1, crop.shape[1]), (TILE_H - 34) / max(1, crop.shape[0]))
            resized = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))),
                                 interpolation=cv2.INTER_CUBIC)
            tile = np.zeros((TILE_H, TILE_W, 3), np.uint8)
            ox, oy = (TILE_W - resized.shape[1]) // 2, 4 + (TILE_H - 34 - resized.shape[0]) // 2
            tile[oy:oy + resized.shape[0], ox:ox + resized.shape[1]] = resized
            title = f"{video} f{frame} {target['class']} ID {target['track_id']} len={target['length']}"
            cv2.putText(tile, title, (6, TILE_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    out_path = OUTPUT / "newly_short_tracklets.jpg"
    if not cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise RuntimeError(f"Could not write {out_path}")
    manifest = [{key: row[key] for key in ("video", "track_id", "class", "length", "median_conf", "frames")}
                for row in new_tracks]
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"new_short_tracks": len(new_tracks), "frames": len(tiles), "image": str(out_path)}, indent=2))


if __name__ == "__main__":
    main()
