"""Audit V97 tracklets containing only 1–5 boxes across all 13 videos.

The duplicate-link rule is inherited unchanged from the existing same-class
vehicle-conflict audit and generalized to every annotated class. Results are
review candidates only; this script never edits a label.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
MIN_KEEPER_FRAMES = 8
MIN_KEEPER_CONF = 0.60
MIN_CONF_MARGIN = 0.18
MIN_DUPLICATE_IOU = 0.84


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def category_group(label):
    return "two_wheeler" if label in {"motorcycle", "bicycle"} else label


def audit_video(path):
    frames = []
    tracks = defaultdict(list)
    untracked_counts = Counter()
    invalid = []
    with path.open(encoding="utf-8") as stream:
        for frame_index, line in enumerate(stream):
            record = json.loads(line)
            detections = record["detections"]
            frames.append(detections)
            for det_index, row in enumerate(detections):
                x1, y1, x2, y2 = row["xyxy"]
                if x2 <= x1 or y2 <= y1:
                    invalid.append({"frame": frame_index, "index": det_index, "box": row})
                track_id = row.get("track_id")
                if track_id is None:
                    untracked_counts[row["class"]] += 1
                else:
                    tracks[track_id].append((frame_index, det_index, row))

    short = {track: points for track, points in tracks.items() if 1 <= len(points) <= 5}
    candidates = []
    for weak_id, points in short.items():
        keeper_id = None
        evidence = []
        for frame_index, weak_index, weak in points:
            matches = []
            for strong_index, strong in enumerate(frames[frame_index]):
                strong_id = strong.get("track_id")
                if strong_id is None or strong_id == weak_id or strong["class"] != weak["class"]:
                    continue
                if category_group(strong["class"]) != category_group(weak["class"]):
                    continue
                if len(tracks.get(strong_id, ())) < max(MIN_KEEPER_FRAMES, len(points) * 2):
                    continue
                if strong["conf"] < max(MIN_KEEPER_CONF, weak["conf"] + MIN_CONF_MARGIN):
                    continue
                overlap = box_iou(weak["xyxy"], strong["xyxy"])
                if overlap >= MIN_DUPLICATE_IOU:
                    matches.append((overlap, strong_index, strong))
            if len(matches) != 1:
                break
            overlap, strong_index, strong = matches[0]
            if keeper_id is not None and strong["track_id"] != keeper_id:
                break
            keeper_id = strong["track_id"]
            evidence.append({
                "frame": frame_index,
                "weak_index": weak_index,
                "keeper_index": strong_index,
                "iou": round(overlap, 4),
                "weak": weak,
                "keeper": strong,
            })
        if len(evidence) == len(points):
            candidates.append({
                "video": path.stem,
                "weak_id": weak_id,
                "keeper_id": keeper_id,
                "class": points[0][2]["class"],
                "length": len(points),
                "weak_median_conf": round(median(p[2]["conf"] for p in points), 4),
                "evidence": evidence,
            })

    untracked_duplicates = []
    for frame_index, detections in enumerate(frames):
        for weak_index, weak in enumerate(detections):
            if weak.get("track_id") is not None:
                continue
            matches = []
            for strong_index, strong in enumerate(detections):
                strong_id = strong.get("track_id")
                if strong_id is None or strong["class"] != weak["class"]:
                    continue
                if category_group(strong["class"]) != category_group(weak["class"]):
                    continue
                if len(tracks.get(strong_id, ())) < MIN_KEEPER_FRAMES:
                    continue
                if strong["conf"] < max(MIN_KEEPER_CONF, weak["conf"] + MIN_CONF_MARGIN):
                    continue
                overlap = box_iou(weak["xyxy"], strong["xyxy"])
                if overlap >= MIN_DUPLICATE_IOU:
                    matches.append((overlap, strong_index, strong))
            if len(matches) == 1:
                overlap, strong_index, strong = matches[0]
                untracked_duplicates.append({
                    "video": path.stem,
                    "frame": frame_index,
                    "weak_index": weak_index,
                    "keeper_index": strong_index,
                    "iou": round(overlap, 4),
                    "class": weak["class"],
                    "weak": weak,
                    "keeper": strong,
                })

    counts = Counter(row[2]["class"] for points in short.values() for row in points)
    track_counts = Counter(points[0][2]["class"] for points in short.values())
    length_counts = Counter(len(points) for points in short.values())
    details = []
    for track, points in short.items():
        details.append({
            "track_id": track,
            "class": points[0][2]["class"],
            "length": len(points),
            "median_conf": round(median(p[2]["conf"] for p in points), 4),
            "frames": [p[0] for p in points],
            "boxes": [p[2]["xyxy"] for p in points],
            "detections": [p[2] for p in points],
        })
    return {
        "short_tracks": details,
        "short_track_count": len(short),
        "short_box_count": sum(len(points) for points in short.values()),
        "track_counts_by_class": dict(track_counts),
        "box_counts_by_class": dict(counts),
        "track_counts_by_length": {str(k): v for k, v in sorted(length_counts.items())},
        "high_overlap_duplicate_candidates": candidates,
        "untracked_duplicate_candidates": untracked_duplicates,
        "invalid_boxes": invalid,
        "untracked_detections_by_class": dict(untracked_counts),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, default=97)
    args = parser.parse_args()
    source = ROOT / f"botsort_by_class_60_repaired_v{args.version}"
    output = ROOT / "gap_redetection_review" / f"short_track_audit_v{args.version}.json"
    report = {path.stem: audit_video(path) for path in sorted(source.glob("*.jsonl"))}
    if len(report) != 13:
        raise RuntimeError(f"Expected 13 videos, found {len(report)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "version": args.version,
        "source": source.name,
        "duplicate_rule": {
            "keeper_min_frames": MIN_KEEPER_FRAMES,
            "keeper_min_confidence": MIN_KEEPER_CONF,
            "confidence_margin": MIN_CONF_MARGIN,
            "same_frame_iou": MIN_DUPLICATE_IOU,
        },
        "videos": report,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    total_tracks = sum(v["short_track_count"] for v in report.values())
    total_boxes = sum(v["short_box_count"] for v in report.values())
    total_candidates = sum(len(v["high_overlap_duplicate_candidates"]) for v in report.values())
    total_untracked = sum(len(v["untracked_duplicate_candidates"]) for v in report.values())
    total_invalid = sum(len(v["invalid_boxes"]) for v in report.values())
    print("short tracks", total_tracks, "boxes", total_boxes,
          "tracked duplicate candidates", total_candidates,
          "untracked duplicate candidates", total_untracked,
          "invalid boxes", total_invalid)
    for video, data in report.items():
        print(video, "tracks", data["track_counts_by_length"],
              "duplicates", len(data["high_overlap_duplicate_candidates"]),
              "untracked dupes", len(data["untracked_duplicate_candidates"]),
              "invalid", len(data["invalid_boxes"]), flush=True)
    print("Wrote", output, flush=True)


if __name__ == "__main__":
    main()
