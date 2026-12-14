"""Create the guarded V225 applier from the V224 repair implementation."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "apply_short_track_containment_repairs_v224.py"
TARGET = HERE / "apply_short_track_containment_repairs_v225.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ('"Apply exact V224 visual adjudications to the V223 pseudolabels."', '"Apply exact V225 visual adjudications to the V224 pseudolabels."'),
    ('"botsort_by_class_60_repaired_v223"', '"botsort_by_class_60_repaired_v224"'),
    ('"botsort_by_class_60_repaired_v224"\nSTAGING', '"botsort_by_class_60_repaired_v225"\nSTAGING'),
    ('"botsort_by_class_60_repaired_v224.partial"', '"botsort_by_class_60_repaired_v225.partial"'),
    ('"short_track_containment_review_v224_batch1"', '"short_track_containment_review_v225_batch1"'),
    ('"short_track_containment_decision_v224.json"', '"short_track_containment_decision_v225.json"'),
    ('V224 output/staging/decision exists; refusing to overwrite', 'V225 output/staging/decision exists; refusing to overwrite'),
    ('parent.get("version") != 223', 'parent.get("version") != 224'),
    ('V223 integrity must pass before applying V224', 'V224 integrity must pass before applying V225'),
    ('outcomes.get("adjudication_source_version") != 223 or outcomes.get("target_label_version") != 224', 'outcomes.get("adjudication_source_version") != 224 or outcomes.get("target_label_version") != 225'),
    ('Unexpected V224 source/target versions', 'Unexpected V225 source/target versions'),
    ('len(reviewed) != 39 or len(candidates) != 39', 'len(reviewed) != 28 or len(candidates) != 28'),
    ('Expected exactly the 39 rendered candidates to be adjudicated', 'Expected exactly the 28 rendered candidates to be adjudicated'),
    ('"REMOVE_TRACKED": 21, "HOLD": 18', '"REMOVE_TRACKED": 16, "HOLD": 12'),
    ('Unexpected V224 verdict counts', 'Unexpected V225 verdict counts'),
    ('len(tracked_remove) != 53', 'len(tracked_remove) != 35'),
    ('Unexpected V224 targets', 'Unexpected V225 targets'),
    ('(frames, input_boxes) != (26667, 2162324)', '(frames, input_boxes) != (26667, 2162271)'),
    ('Unexpected V223 totals', 'Unexpected V224 totals'),
    ('Unexpected V224 output total', 'Unexpected V225 output total'),
    ('"version": 224, "parent_version": 223', '"version": 225, "parent_version": 224'),
    ('only exact root-adjudicated V223 short-track rows with same-frame keepers were removed', 'only exact root-adjudicated V224 short-track rows with same-frame keepers were removed'),
    ('all ambiguous short-track candidates were preserved', 'ambiguous short-track candidates were preserved, including the HUCE002 image-edge person case'),
    ('all untouched detections and frame metadata reconstruct exactly from V223', 'all untouched detections and frame metadata reconstruct exactly from V224'),
    ('"source_version": 223, "target_version": 224', '"source_version": 224, "target_version": 225'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected applier fragment: {old}")
    text = text.replace(old, new)
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
