"""Find unreviewed 1-5-box tracks nested in longer same-class tracks.

This is a review-candidate generator only. High containment can be a duplicate
fragment, but can also occur under occlusion; it never edits labels.
"""
import json
from collections import defaultdict
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v220"
OUT = GAP / "short_track_containment_duplicates_v220.json"
EXCLUDE_BATCH = "short_track_noise_review_v221_batch1"
MIN_CONTAINMENT = 0.90
MIN_FRAME_COVERAGE = 0.80
MIN_KEEPER_LENGTH = 6


def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h


def track_ids(value, inherited_video=None, result=None):
    if result is None:
        result = set()
    if isinstance(value, list):
        for item in value:
            track_ids(item, inherited_video, result)
        return result
    if not isinstance(value, dict):
        return result
    video = value.get("video") or value.get("video_id") or inherited_video
    if isinstance(video, str):
        for key in ("track_id", "weak_id", "keeper_id", "tracked_id", "candidate_track_id"):
            item = value.get(key)
            if item is not None:
                try:
                    result.add((video, int(item)))
                except (TypeError, ValueError):
                    pass
    for child in value.values():
        if isinstance(child, (dict, list)):
            track_ids(child, video, result)
    return result


def reviewed_ids():
    result = set()
    for name in ("review_candidates.json", "candidates.json", "manifest.json", "review_outcomes.json"):
        for path in GAP.rglob(name):
            if EXCLUDE_BATCH in path.parts:
                continue
            try:
                result.update(track_ids(json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, json.JSONDecodeError):
                continue
    return result


def main():
    excluded = reviewed_ids()
    reports = []
    for path in sorted(SOURCE.glob("*.jsonl")):
        video = path.stem
        frames = [json.loads(line) for line in path.open(encoding="utf-8")]
        tracks = defaultdict(list)
        by_frame = []
        for frame_index, record in enumerate(frames):
            tracked = [row for row in record["detections"] if row.get("track_id") is not None]
            by_frame.append(tracked)
            for row in tracked:
                tracks[int(row["track_id"])].append((frame_index, row))
        lengths = {track_id: len(rows) for track_id, rows in tracks.items()}
        for weak_id, weak_rows in tracks.items():
            if not 1 <= len(weak_rows) <= 5 or (video, weak_id) in excluded:
                continue
            weak_class = weak_rows[0][1]["class"]
            if any(row["class"] != weak_class for _, row in weak_rows):
                continue
            support = defaultdict(dict)
            weak_areas = {frame: box_area(row["xyxy"]) for frame, row in weak_rows}
            for frame, weak in weak_rows:
                weak_area = weak_areas[frame]
                if weak_area <= 0:
                    continue
                for keeper in by_frame[frame]:
                    keeper_id = int(keeper["track_id"])
                    if keeper_id == weak_id or keeper["class"] != weak_class or lengths.get(keeper_id, 0) < MIN_KEEPER_LENGTH:
                        continue
                    inter = intersection(weak["xyxy"], keeper["xyxy"])
                    coverage = inter / weak_area
                    if coverage < MIN_CONTAINMENT:
                        continue
                    keeper_area = box_area(keeper["xyxy"])
                    union = weak_area + keeper_area - inter
                    iou = inter / union if union > 0 else 0.0
                    support[keeper_id][frame] = {
                        "coverage": round(coverage, 4),
                        "iou": round(iou, 4),
                        "weak_conf": float(weak["conf"]),
                        "keeper_conf": float(keeper["conf"]),
                        "weak_xyxy": weak["xyxy"],
                        "keeper_xyxy": keeper["xyxy"],
                    }
            ranked = []
            for keeper_id, matches in support.items():
                frame_coverage = len(matches) / len(weak_rows)
                if frame_coverage < MIN_FRAME_COVERAGE:
                    continue
                mean_containment = sum(x["coverage"] for x in matches.values()) / len(matches)
                ranked.append((frame_coverage, mean_containment, keeper_id, matches))
            if not ranked:
                continue
            ranked.sort(key=lambda item: (item[0], item[1], lengths[item[2]]), reverse=True)
            frame_coverage, mean_containment, keeper_id, matches = ranked[0]
            reports.append({
                "video": video,
                "class": weak_class,
                "candidate_track_id": weak_id,
                "candidate_frames": [frame for frame, _ in weak_rows],
                "candidate_length": len(weak_rows),
                "keeper_track_id": keeper_id,
                "keeper_length": lengths[keeper_id],
                "matched_frames": sorted(matches),
                "frame_coverage": round(frame_coverage, 4),
                "mean_candidate_containment": round(mean_containment, 4),
                "matched_geometry": {str(k): v for k, v in sorted(matches.items())},
                "competing_keeper_count": len(ranked) - 1,
                "review_status": "UNREVIEWED_CANDIDATE_ONLY",
            })
    reports.sort(key=lambda item: (-item["frame_coverage"], -item["mean_candidate_containment"], -item["keeper_length"], item["video"], item["candidate_track_id"]))
    payload = {
        "source_version": 220,
        "candidate_length_range": [1, 5],
        "keeper_minimum_length": MIN_KEEPER_LENGTH,
        "minimum_candidate_containment": MIN_CONTAINMENT,
        "minimum_candidate_frame_coverage": MIN_FRAME_COVERAGE,
        "excluded_previously_reviewed_video_track_ids": len(excluded),
        "candidate_count": len(reports),
        "rule_note": "Same-class geometric containment nominates tracks for visual review only; no labels were changed and containment alone is not a deletion rule.",
        "candidates": reports,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"candidate_count": len(reports), "excluded_prior_ids": len(excluded), "path": str(OUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
