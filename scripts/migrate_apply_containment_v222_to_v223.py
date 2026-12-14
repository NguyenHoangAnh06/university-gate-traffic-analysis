"""Prepare the V223 exact-row apply script from the guarded V222 template."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "apply_short_track_containment_repairs_v222.py"
TARGET = HERE / "apply_short_track_containment_repairs_v223.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ("V222", "V223"),
    ("V221", "V222"),
    ("botsort_by_class_60_repaired_v222", "botsort_by_class_60_repaired_v223"),
    ("botsort_by_class_60_repaired_v221", "botsort_by_class_60_repaired_v222"),
    ("botsort_by_class_60_repaired_v223.partial", "botsort_by_class_60_repaired_v223.partial"),
    ("short_track_containment_review_v222_batch1", "short_track_containment_review_v223_batch1"),
    ("short_track_containment_decision_v222.json", "short_track_containment_decision_v223.json"),
    ('parent.get("version") != 221', 'parent.get("version") != 222'),
    ('outcomes.get("adjudication_source_version") != 221', 'outcomes.get("adjudication_source_version") != 222'),
    ('outcomes.get("target_label_version") != 222', 'outcomes.get("target_label_version") != 223'),
    ('len(reviewed) != 60 or len(candidates) != 60', 'len(reviewed) != 48 or len(candidates) != 48'),
    ('exactly the 60 rendered candidates', 'exactly the 48 rendered candidates'),
    ('"REMOVE_TRACKED": 23, "HOLD": 36, "PARTIAL_REMOVE_TRACKED": 1', '"REMOVE_TRACKED": 22, "HOLD": 25, "PARTIAL_REMOVE_TRACKED": 1'),
    ('len(tracked_remove) != 66', 'len(tracked_remove) != 59'),
    ('(26667, 2162449)', '(26667, 2162383)'),
    ('"version": 222, "parent_version": 221', '"version": 223, "parent_version": 222'),
    ('the unpaired HUCE001 candidate row at frame 352 was preserved', 'the unpaired VUTM002 candidate row at frame 922 was preserved'),
    ('source_version": 221, "target_version": 222', 'source_version": 222, "target_version": 223'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected apply-script fragment: {old}")
    text = text.replace(old, new)
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
