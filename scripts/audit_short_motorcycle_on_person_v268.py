"""Build the cross-video motorcycle-inside-person queue for V268."""

import importlib.util
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
BASE_SCRIPT = Path(__file__).with_name("audit_short_motorcycle_on_person_v263.py")
spec = importlib.util.spec_from_file_location("motorcycle_person_audit", BASE_SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

audit.VERSION = 268
audit.LABELS = ROOT / "botsort_by_class_60_repaired_v268"
audit.AUDIT = GAP / "short_track_audit_v268.json"
audit.OUT = GAP / "short_motorcycle_on_person_review_queue_v268.json"


if __name__ == "__main__":
    audit.main()
