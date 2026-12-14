"""Find high-IoU untracked vehicle hypotheses overlapping tracked boxes in V186."""

import argparse
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
LABELS = ROOT / "botsort_by_class_60_repaired_v186"
OUT = ROOT / "gap_redetection_review" / "untracked_short_cross_class_pairs_v186.json"
CLASSES = {"bicycle", "motorcycle", "car", "truck", "bus"}


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def audit_video(path):
    lengths = Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            for row in json.loads(line)["detections"]:
                if row.get("class") in CLASSES and row.get("track_id") is not None:
                    lengths[row["track_id"]] += 1

    pairs = []
    frames = boxes = 0
    with path.open(encoding="utf-8") as stream:
        for frame, line in enumerate(stream):
            detections = json.loads(line)["detections"]
            frames += 1
            boxes += len(detections)
            tracked = [row for row in detections
                       if row.get("class") in CLASSES and row.get("track_id") is not None]
            untracked = [row for row in detections
                         if row.get("class") in CLASSES and row.get("track_id") is None]
            for weak in untracked:
                for keeper in tracked:
                    if weak["class"] == keeper["class"]:
                        continue
                    overlap = iou(weak["xyxy"], keeper["xyxy"])
                    if overlap < 0.94:
                        continue
                    if overlap < 0.985 and lengths[keeper["track_id"]] > 5:
                        continue
                    pairs.append({
                        "video": path.stem, "frame": frame, "iou": round(overlap, 6),
                        "untracked": weak, "tracked": keeper,
                        "tracked_length": lengths[keeper["track_id"]],
                    })
    return {"frames": frames, "boxes": boxes, "pairs": pairs}


def main():
    global LABELS, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, default=186, help="label version to scan")
    args = parser.parse_args()
    LABELS = ROOT / f"botsort_by_class_60_repaired_v{args.version}"
    OUT = ROOT / "gap_redetection_review" / f"untracked_short_cross_class_pairs_v{args.version}.json"
    files = sorted(LABELS.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 label files, found {len(files)}")
    results = {path.stem: audit_video(path) for path in files}
    pairs = [pair for result in results.values() for pair in result["pairs"]]
    pairs.sort(key=lambda row: (row["iou"], row["tracked_length"] <= 5), reverse=True)
    payload = {
        "version": args.version,
        "method": "Same-frame cross-class untracked-vs-tracked vehicle boxes; IoU >=0.985 for any keeper or >=0.94 when keeper has <=5 boxes.",
        "warning": "Review candidates only. A high-overlap pair can still reflect occlusion or class ambiguity.",
        "videos": len(files),
        "frames": sum(result["frames"] for result in results.values()),
        "boxes": sum(result["boxes"] for result in results.values()),
        "candidate_pairs": len(pairs),
        "pairs_by_video": {video: len(result["pairs"]) for video, result in results.items()},
        "pairs": pairs,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("videos", "frames", "boxes", "candidate_pairs", "pairs_by_video")}, indent=2))
    for pair in pairs[:100]:
        print(pair["video"], pair["frame"], pair["untracked"]["class"],
              pair["tracked"]["class"], pair["tracked"].get("track_id"),
              "n", pair["tracked_length"], "IoU", pair["iou"], flush=True)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
