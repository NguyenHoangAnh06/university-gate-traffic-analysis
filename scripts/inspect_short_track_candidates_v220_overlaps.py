"""Summarize exact same-frame overlaps for V220 short-track candidates."""
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
BATCH = ROOT / "gap_redetection_review" / "short_track_noise_review_v220_batch1"
SOURCE = ROOT / "botsort_by_class_60_repaired_v219"
OUT = BATCH / "overlap_context.json"


def intersection(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def main():
    candidates = json.loads((BATCH / "review_candidates.json").read_text(encoding="utf-8"))
    by_video = {}
    for candidate in candidates:
        by_video.setdefault(candidate["video"], []).append(candidate)

    result = []
    for video, video_candidates in by_video.items():
        frame_ids = sorted({int(frame) for c in video_candidates for frame in c["frames"]})
        records = {}
        wanted = set(frame_ids)
        with (SOURCE / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                if frame in wanted:
                    records[frame] = json.loads(line)
        if set(records) != wanted:
            raise RuntimeError(f"Missing source frames for {video}: {sorted(wanted - set(records))}")

        for candidate in video_candidates:
            for frame, box in zip(candidate["frames"], candidate["boxes"]):
                frame = int(frame)
                candidate_area = area(box)
                overlaps = []
                for other in records[frame]["detections"]:
                    if other.get("track_id") == candidate["track_id"]:
                        continue
                    other_box = other["xyxy"]
                    inter = intersection(box, other_box)
                    if inter <= 0:
                        continue
                    other_area = area(other_box)
                    union = candidate_area + other_area - inter
                    iou = inter / union if union > 0 else 0.0
                    containment = inter / candidate_area if candidate_area > 0 else 0.0
                    if iou >= 0.08 or containment >= 0.20:
                        overlaps.append({
                            "class": other["class"],
                            "track_id": other.get("track_id"),
                            "conf": other.get("conf"),
                            "iou": round(iou, 3),
                            "candidate_containment": round(containment, 3),
                            "xyxy": other_box,
                        })
                if overlaps:
                    result.append({
                        "review_index": candidate["review_index"],
                        "video": video,
                        "frame": frame,
                        "class": candidate["class"],
                        "track_id": int(candidate["track_id"]),
                        "candidate_xyxy": box,
                        "overlaps": sorted(overlaps, key=lambda row: (-row["candidate_containment"], -row["iou"])),
                    })

    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"overlap_records": len(result), "path": str(OUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
