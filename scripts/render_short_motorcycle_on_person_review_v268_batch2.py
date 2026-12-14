"""Render the next unreviewed motorcycle-on-person queue for V268."""

import importlib.util
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
BASE_SCRIPT = Path(__file__).with_name("render_short_motorcycle_on_person_review_v266_batch1.py")
spec = importlib.util.spec_from_file_location("motorcycle_person_renderer", BASE_SCRIPT)
wrapper_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wrapper_module)
renderer = wrapper_module.renderer

renderer.VERSION = 268
renderer.LABELS = ROOT / "botsort_by_class_60_repaired_v268"
renderer.QUEUE = GAP / "short_motorcycle_on_person_review_queue_v268.json"
renderer.OUT = GAP / "motorcycle_on_person_review_v268_batch2"
renderer.SOURCE_FRAMES = renderer.OUT / "source_frames"
renderer.FOCUS = renderer.OUT / "focus_tracks"
renderer.frame_renderer.SOURCE = renderer.LABELS
renderer.frame_renderer.OUT = renderer.OUT
renderer.frame_renderer.SOURCE_FRAMES = renderer.SOURCE_FRAMES


if __name__ == "__main__":
    renderer.main()
