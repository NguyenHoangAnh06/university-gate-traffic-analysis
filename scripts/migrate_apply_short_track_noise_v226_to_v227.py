"""Create the guarded V227 applier from the V221 sparse-noise implementation."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "apply_short_track_noise_repairs_v221.py"
TARGET = HERE / "apply_short_track_noise_repairs_v227.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ('"Apply only the exact rows adjudicated for V221\'s sparse-track review."', '"Apply only the exact rows adjudicated for V227\'s broad sparse-track review."'),
    ('"botsort_by_class_60_repaired_v220"', '"botsort_by_class_60_repaired_v226"'),
    ('"botsort_by_class_60_repaired_v221"', '"botsort_by_class_60_repaired_v227"'),
    ('"botsort_by_class_60_repaired_v221.partial"', '"botsort_by_class_60_repaired_v227.partial"'),
    ('"short_track_noise_review_v221_batch1"', '"short_track_noise_review_v227_batch1"'),
    ('"short_track_sparse_noise_decision_v221.json"', '"short_track_sparse_noise_decision_v227.json"'),
    ('V221 output/staging/decision exists; refusing to overwrite', 'V227 output/staging/decision exists; refusing to overwrite'),
    ('parent.get("version") != 220', 'parent.get("version") != 226'),
    ('V220 integrity must pass before applying V221', 'V226 integrity must pass before applying V227'),
    ('outcomes.get("adjudication_source_version") != 220 or outcomes.get("target_label_version") != 221', 'outcomes.get("adjudication_source_version") != 226 or outcomes.get("target_label_version") != 227'),
    ('Unexpected V220 outcome versions', 'Unexpected V226 outcome versions'),
    ('len(tracked_remove) != 18', 'len(tracked_remove) != 1'),
    ('Unexpected V221 removal targets', 'Unexpected V227 removal targets'),
    ('(frames, input_boxes) != (26667, 2162467)', '(frames, input_boxes) != (26667, 2162224)'),
    ('Unexpected V220 totals', 'Unexpected V226 totals'),
    ('Unexpected V221 output total', 'Unexpected V227 output total'),
    ('"version": 221, "parent_version": 220', '"version": 227, "parent_version": 226'),
    ('only exact root-adjudicated V220 short-track rows were removed', 'only exact root-adjudicated V226 short-track rows were removed'),
    ('all untouched detections and frame metadata reconstruct exactly from V220', 'all untouched detections and frame metadata reconstruct exactly from V226'),
    ('"source_version": 220, "target_version": 221', '"source_version": 226, "target_version": 227'),
    ('"mounted_rider_is_not_separate_pedestrian": True,', '"background_false_positive_can_be_removed_without_same_frame_keeper": True,'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected applier fragment: {old}")
    text = text.replace(old, new)
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
