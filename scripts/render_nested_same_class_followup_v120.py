"""Render a lower-share V120 batch of unreviewed nested-box candidates."""

import importlib.util
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = Path(__file__).with_name("render_nested_same_class_followup_v115.py")

spec = importlib.util.spec_from_file_location("nested_renderer", SOURCE)
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)
renderer.REPORT = GAP / "nested_same_class_track_pairs_v120.json"
renderer.LABELS = ROOT / "botsort_by_class_60_repaired_v120"
renderer.OUT = GAP / "nested_same_class_followup_v120"
renderer.IMAGE_CACHE = renderer.OUT / "source_frames"


def select(report):
    reviewed = set()
    review_files = (
        "nested_same_class_review_v112/review_cases.json",
        "nested_same_class_followup_v113/review_cases.json",
        "nested_same_class_followup_v114/review_cases.json",
        "nested_same_class_followup_v115/review_cases.json",
        "nested_same_class_followup_v116/review_cases.json",
        "nested_same_class_followup_v117/review_cases.json",
        "nested_same_class_followup_v118/review_cases.json",
        "nested_same_class_followup_v119/review_cases.json",
    )
    for name in review_files:
        for row in json.loads((GAP / name).read_text(encoding="utf-8")):
            reviewed.add((row["video"], row["larger_track_id"], row["smaller_track_id"]))
    result = []
    for video, candidates in report["videos"].items():
        for row in candidates:
            key = (video, row["larger_track_id"], row["smaller_track_id"])
            qualifies = (
                row["nested_frames"] >= 15
                and row["nested_share"] >= 0.70
                and row["longest_nested_run"] >= 8
                and row["median_small_box_coverage"] >= 0.85
                and 1.2 <= row["median_area_ratio"] <= 8.0
            )
            if qualifies and key not in reviewed:
                result.append({"video": video, **row})
    return sorted(result, key=lambda c: (c["video"], -c["nested_frames"]))


renderer.select = select


if __name__ == "__main__":
    renderer.main()
