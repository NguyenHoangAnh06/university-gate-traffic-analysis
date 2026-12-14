"""Create the guarded V224 applier from the V223 repair implementation."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "apply_short_track_containment_repairs_v223.py"
TARGET = HERE / "apply_short_track_containment_repairs_v224.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ('"Apply exact V223 visual adjudications to the V222 pseudolabels."', '"Apply exact V224 visual adjudications to the V223 pseudolabels."'),
    ('"botsort_by_class_60_repaired_v222"', '"botsort_by_class_60_repaired_v223"'),
    ('"botsort_by_class_60_repaired_v223"\nSTAGING', '"botsort_by_class_60_repaired_v224"\nSTAGING'),
    ('"botsort_by_class_60_repaired_v223.partial"', '"botsort_by_class_60_repaired_v224.partial"'),
    ('"short_track_containment_review_v223_batch1"', '"short_track_containment_review_v224_batch1"'),
    ('"short_track_containment_decision_v223.json"', '"short_track_containment_decision_v224.json"'),
    ('"V223 output/staging/decision exists; refusing to overwrite"', '"V224 output/staging/decision exists; refusing to overwrite"'),
    ('parent.get("version") != 222', 'parent.get("version") != 223'),
    ('V222 integrity must pass before applying V223', 'V223 integrity must pass before applying V224'),
    ('outcomes.get("adjudication_source_version") != 222 or outcomes.get("target_label_version") != 223', 'outcomes.get("adjudication_source_version") != 223 or outcomes.get("target_label_version") != 224'),
    ('Unexpected V223 source/target versions', 'Unexpected V224 source/target versions'),
    ('len(reviewed) != 48 or len(candidates) != 48', 'len(reviewed) != 39 or len(candidates) != 39'),
    ('Expected exactly the 48 rendered candidates to be adjudicated', 'Expected exactly the 39 rendered candidates to be adjudicated'),
    ('"REMOVE_TRACKED": 22, "HOLD": 25, "PARTIAL_REMOVE_TRACKED": 1', '"REMOVE_TRACKED": 21, "HOLD": 18, "PARTIAL_REMOVE_TRACKED": 0'),
    ('Unexpected V223 verdict counts', 'Unexpected V224 verdict counts'),
    ('len(tracked_remove) != 59', 'len(tracked_remove) != 53'),
    ('Unexpected V223 targets', 'Unexpected V224 targets'),
    ('(frames, input_boxes) != (26667, 2162383)', '(frames, input_boxes) != (26667, 2162324)'),
    ('Unexpected V222 totals', 'Unexpected V223 totals'),
    ('Unexpected V223 output total', 'Unexpected V224 output total'),
    ('"version": 223, "parent_version": 222', '"version": 224, "parent_version": 223'),
    ('only exact root-adjudicated V222 short-track rows with same-frame keepers were removed', 'only exact root-adjudicated V223 short-track rows with same-frame keepers were removed'),
    ('the unpaired VUTM002 candidate row at frame 922 was preserved', 'all ambiguous short-track candidates were preserved'),
    ('all untouched detections and frame metadata reconstruct exactly from V222', 'all untouched detections and frame metadata reconstruct exactly from V223'),
    ('"source_version": 222, "target_version": 223', '"source_version": 223, "target_version": 224'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected applier fragment: {old}")
    text = text.replace(old, new)
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
