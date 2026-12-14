"""Aggregate same-frame, near-identical tracked-box pairs in V145 labels.

This is a review audit, not an automatic repair. It groups repeated overlaps
by video and track pair so long-lived duplicate/error patterns can be checked
visually before a repair is approved.
"""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
THRESHOLD = 0.90


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def runs(frames):
    if not frames:
        return []
    result = []
    start = previous = frames[0]
    for frame in frames[1:]:
        if frame == previous + 1:
            previous = frame
        else:
            result.append([start, previous])
            start = previous = frame
    result.append([start, previous])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, default=145)
    args = parser.parse_args()
    labels_dir = ROOT / f"botsort_by_class_60_repaired_v{args.version}"
    out_path = ROOT / "gap_redetection_review" / f"near_identical_box_pairs_v{args.version}.json"
    groups = defaultdict(lambda: {"frames": [], "ious": [], "boxes": [], "metadata": Counter()})
    track_stats = defaultdict(lambda: {"count": 0, "first": None, "last": None,
                                       "raw_labels": Counter(), "repairs": Counter()})
    total_frames = total_boxes = total_pairs = qualifying_pairs = 0

    files = sorted(labels_dir.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 label files, found {len(files)}")
    for path in files:
        video = path.stem
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                record = json.loads(line)
                detections = record["detections"]
                total_frames += 1
                total_boxes += len(detections)
                for row in detections:
                    tid = row.get("track_id")
                    if tid is None:
                        continue
                    stat = track_stats[(video, tid, row.get("class"))]
                    stat["count"] += 1
                    stat["first"] = frame if stat["first"] is None else min(stat["first"], frame)
                    stat["last"] = frame if stat["last"] is None else max(stat["last"], frame)
                    stat["raw_labels"][str(row.get("raw_label"))] += 1
                    stat["repairs"][str(row.get("track_repair"))] += 1
                tracked = [row for row in detections if row.get("track_id") is not None]
                for i, a in enumerate(tracked):
                    for b in tracked[i + 1:]:
                        if a["track_id"] == b["track_id"]:
                            continue
                        total_pairs += 1
                        iou = box_iou(a["xyxy"], b["xyxy"])
                        if iou < THRESHOLD:
                            continue
                        qualifying_pairs += 1
                        first, second = a, b
                        left = (first["track_id"], str(first.get("class")))
                        right = (second["track_id"], str(second.get("class")))
                        if right < left:
                            left, right = right, left
                            first, second = second, first
                        key = (video, left[0], left[1], right[0], right[1])
                        group = groups[key]
                        group["frames"].append(frame)
                        group["ious"].append(iou)
                        group["boxes"].append([first["xyxy"], second["xyxy"]])
                        group["metadata"][f"{first.get('raw_label')}|{first.get('track_repair')}|{second.get('raw_label')}|{second.get('track_repair')}"] += 1

    results = []
    for (video, id_a, class_a, id_b, class_b), group in groups.items():
        frames = sorted(group["frames"])
        stat_a = track_stats[(video, id_a, class_a)]
        stat_b = track_stats[(video, id_b, class_b)]
        results.append({
            "video": video,
            "track_a": {"id": id_a, "class": class_a, **{
                key: (dict(value) if isinstance(value, Counter) else value)
                for key, value in stat_a.items()
            }},
            "track_b": {"id": id_b, "class": class_b, **{
                key: (dict(value) if isinstance(value, Counter) else value)
                for key, value in stat_b.items()
            }},
            "overlap_frames": len(frames),
            "overlap_runs": runs(frames),
            "iou_min": round(min(group["ious"]), 6),
            "iou_median": round(statistics.median(group["ious"]), 6),
            "iou_max": round(max(group["ious"]), 6),
            "sample_boxes_first_5": [
                {"frame": frame, "a_xyxy": boxes[0], "b_xyxy": boxes[1]}
                for frame, boxes in list(zip(frames, group["boxes"]))[:5]
            ],
            "metadata_patterns": dict(group["metadata"]),
        })
    results.sort(key=lambda row: (row["overlap_frames"], row["iou_median"]), reverse=True)
    payload = {
        "version": args.version,
        "iou_threshold": THRESHOLD,
        "method": "same-frame different tracked IDs, IoU >= threshold; grouped by video and class/ID pair",
        "warning": "Candidates only. Overlap may be valid for nested objects or class ambiguity; inspect source frames before editing.",
        "videos": len(files),
        "frames": total_frames,
        "boxes": total_boxes,
        "all_tracked_pairs_compared": total_pairs,
        "qualifying_pair_observations": qualifying_pairs,
        "unique_video_track_pairs": len(results),
        "pairs_with_at_least_2_overlap_frames": sum(row["overlap_frames"] >= 2 for row in results),
        "pairs": results,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in (
        "videos", "frames", "boxes", "qualifying_pair_observations",
        "unique_video_track_pairs", "pairs_with_at_least_2_overlap_frames",
    )}, indent=2))
    for row in results[:60]:
        print(f"{row['overlap_frames']:4d} overlap {row['video']} "
              f"{row['track_a']['class']}:{row['track_a']['id']} vs "
              f"{row['track_b']['class']}:{row['track_b']['id']} "
              f"IoU={row['iou_median']:.3f} runs={row['overlap_runs'][:4]} "
              f"repairs={row['metadata_patterns']}")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
