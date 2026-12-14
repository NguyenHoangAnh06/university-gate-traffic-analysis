"""Build the long-gap ID reacquisition candidate audit for V267 labels."""

import importlib.util
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
BASE_SCRIPT = Path(__file__).with_name("audit_long_gap_reacquisition_all_classes_v263.py")
spec = importlib.util.spec_from_file_location("long_gap_reacquisition_audit", BASE_SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

audit.VERSION = 267
audit.SOURCE = ROOT / "botsort_by_class_60_repaired_v267"
audit.OUT = ROOT / "gap_redetection_review" / "long_gap_reacquisition_all_classes_v267.json"


if __name__ == "__main__":
    audit.main()
