"""Render the next risk-ranked sparse-track batch from V267 labels."""

import importlib.util
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
BASE_SCRIPT = Path(__file__).with_name("render_short_track_noise_review_v263_batch4.py")
spec = importlib.util.spec_from_file_location("short_track_review_renderer", BASE_SCRIPT)
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)

renderer.VERSION = 267
renderer.SOURCE = ROOT / "botsort_by_class_60_repaired_v267"
renderer.AUDIT = GAP / "short_track_audit_v267.json"
renderer.OUT = GAP / "short_track_noise_review_v267_batch6"
renderer.SOURCE_FRAMES = renderer.OUT / "source_frames"
renderer.FOCUS = renderer.OUT / "focus_tracks"


if __name__ == "__main__":
    renderer.main()
