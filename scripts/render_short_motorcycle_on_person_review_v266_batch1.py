"""Render an unreviewed cross-video class-conflict batch from V266 labels."""

import importlib.util
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
BASE_SCRIPT = Path(__file__).with_name("render_short_motorcycle_on_person_review_v253_batch1.py")
spec = importlib.util.spec_from_file_location("motorcycle_person_renderer", BASE_SCRIPT)
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)

renderer.VERSION = 266
renderer.LABELS = ROOT / "botsort_by_class_60_repaired_v266"
renderer.QUEUE = GAP / "short_motorcycle_on_person_review_queue_v266.json"
renderer.OUT = GAP / "motorcycle_on_person_review_v266_batch1"
renderer.SOURCE_FRAMES = renderer.OUT / "source_frames"
renderer.FOCUS = renderer.OUT / "focus_tracks"
renderer.frame_renderer.SOURCE = renderer.LABELS
renderer.frame_renderer.OUT = renderer.OUT
renderer.frame_renderer.SOURCE_FRAMES = renderer.SOURCE_FRAMES
renderer.frame_renderer.FOCUS = renderer.FOCUS


def collect_crossclass_reviewed():
    """Exclude only tracks previously checked in this specialized geometry queue."""
    reviewed = set()
    for path in GAP.glob("motorcycle_on_person_review_*/review_candidates.json"):
        try:
            candidates = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            continue
        for row in candidates:
            if row.get("video") is not None and row.get("track_id") is not None:
                reviewed.add((row["video"], int(row["track_id"])))
    return reviewed


renderer.frame_renderer.collect_previously_reviewed = collect_crossclass_reviewed


if __name__ == "__main__":
    renderer.main()
