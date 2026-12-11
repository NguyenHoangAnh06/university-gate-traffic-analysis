"""Prepare R37 long-gap candidates using V268 labels and R36 exclusions."""

import importlib.util
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
BASE_SCRIPT = Path(__file__).with_name("render_internal_gap_visual_review_v263_round36.py")
spec = importlib.util.spec_from_file_location("internal_gap_review_renderer", BASE_SCRIPT)
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)

renderer.VERSION = 268
renderer.ROUND = 37
renderer.REPORT = GAP / "long_gap_reacquisition_all_classes_v268.json"
renderer.LABELS = ROOT / "botsort_by_class_60_repaired_v268"
renderer.OUT = GAP / "internal_gap_visual_review_v268_round37"
renderer.IMAGE_CACHE = renderer.OUT / "source_frames"
renderer.frame_renderer.SOURCE = renderer.LABELS
renderer.frame_renderer.OUT = renderer.OUT
renderer.frame_renderer.SOURCE_FRAMES = renderer.IMAGE_CACHE
renderer.ADDITIONAL_REVIEW_SUMMARIES = list(renderer.ADDITIONAL_REVIEW_SUMMARIES) + [
    "internal_gap_visual_review_v263_round36/summary.json"
]


if __name__ == "__main__":
    renderer.main()
