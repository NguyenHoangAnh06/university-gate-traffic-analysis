"""Create the guarded V226 applier from the V225 repair implementation."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "apply_short_track_containment_repairs_v225.py"
TARGET = HERE / "apply_short_track_containment_repairs_v226.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ('"Apply exact V225 visual adjudications to the V224 pseudolabels."', '"Apply exact V226 visual adjudications to the V225 pseudolabels."'),
    ('"botsort_by_class_60_repaired_v224"', '"botsort_by_class_60_repaired_v225"'),
    ('"botsort_by_class_60_repaired_v225"\nSTAGING', '"botsort_by_class_60_repaired_v226"\nSTAGING'),
    ('"botsort_by_class_60_repaired_v225.partial"', '"botsort_by_class_60_repaired_v226.partial"'),
    ('"short_track_containment_review_v225_batch1"', '"short_track_containment_review_v226_batch1"'),
    ('"short_track_containment_decision_v225.json"', '"short_track_containment_decision_v226.json"'),
    ('V225 output/staging/decision exists; refusing to overwrite', 'V226 output/staging/decision exists; refusing to overwrite'),
    ('parent.get("version") != 224', 'parent.get("version") != 225'),
    ('V224 integrity must pass before applying V225', 'V225 integrity must pass before applying V226'),
    ('outcomes.get("adjudication_source_version") != 224 or outcomes.get("target_label_version") != 225', 'outcomes.get("adjudication_source_version") != 225 or outcomes.get("target_label_version") != 226'),
    ('Unexpected V225 source/target versions', 'Unexpected V226 source/target versions'),
    ('len(reviewed) != 28 or len(candidates) != 28', 'len(reviewed) != 12 or len(candidates) != 12'),
    ('Expected exactly the 28 rendered candidates to be adjudicated', 'Expected exactly the 12 rendered candidates to be adjudicated'),
    ('"REMOVE_TRACKED": 16, "HOLD": 12', '"REMOVE_TRACKED": 8, "HOLD": 4'),
    ('Unexpected V225 verdict counts', 'Unexpected V226 verdict counts'),
    ('len(tracked_remove) != 35', 'len(tracked_remove) != 12'),
    ('Unexpected V225 targets', 'Unexpected V226 targets'),
    ('(frames, input_boxes) != (26667, 2162271)', '(frames, input_boxes) != (26667, 2162236)'),
    ('Unexpected V224 totals', 'Unexpected V225 totals'),
    ('Unexpected V225 output total', 'Unexpected V226 output total'),
    ('"version": 225, "parent_version": 224', '"version": 226, "parent_version": 225'),
    ('only exact root-adjudicated V224 short-track rows with same-frame keepers were removed', 'only exact root-adjudicated V225 short-track rows with same-frame keepers were removed'),
    ('ambiguous short-track candidates were preserved, including the HUCE002 image-edge person case', 'all ambiguous short-track candidates were preserved'),
    ('all untouched detections and frame metadata reconstruct exactly from V224', 'all untouched detections and frame metadata reconstruct exactly from V225'),
    ('"source_version": 224, "target_version": 225', '"source_version": 225, "target_version": 226'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected applier fragment: {old}")
    text = text.replace(old, new)
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
