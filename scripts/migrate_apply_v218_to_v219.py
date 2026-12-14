from pathlib import Path

source = Path(__file__).with_name("apply_short_track_noise_repairs_v218.py")
target = Path(__file__).with_name("apply_short_track_noise_repairs_v219.py")
text = source.read_text(encoding="utf-8")
replacements = [
    ("V218's sparse-track review", "V219's sparse-track review"),
    ("botsort_by_class_60_repaired_v217", "botsort_by_class_60_repaired_v218"),
    ("botsort_by_class_60_repaired_v218.partial", "botsort_by_class_60_repaired_v219.partial"),
    ("botsort_by_class_60_repaired_v218", "botsort_by_class_60_repaired_v219"),
    ("short_track_noise_review_v218_batch1", "short_track_noise_review_v219_batch1"),
    ("short_track_sparse_noise_decision_v218.json", "short_track_sparse_noise_decision_v219.json"),
    ('parent.get("version") != 217', 'parent.get("version") != 218'),
    ("V215 integrity must pass before applying V216", "V218 integrity must pass before applying V219"),
    ('outcomes.get("adjudication_source_version") != 217 or outcomes.get("target_label_version") != 218', 'outcomes.get("adjudication_source_version") != 218 or outcomes.get("target_label_version") != 219'),
    ("len(tracked_remove) != 36", "len(tracked_remove) != 15"),
    ("Unexpected V218 removal targets", "Unexpected V219 removal targets"),
    ("(frames, input_boxes) != (26667, 2162545)", "(frames, input_boxes) != (26667, 2162509)"),
    ("Unexpected V217 totals", "Unexpected V218 totals"),
    ("only exact root-adjudicated V217 short-track rows were removed", "only exact root-adjudicated V218 short-track rows were removed"),
    ("Unexpected V218 output total", "Unexpected V219 output total"),
    ('"version": 218, "parent_version": 217', '"version": 219, "parent_version": 218'),
    ("all untouched detections and frame metadata reconstruct exactly from V215", "all untouched detections and frame metadata reconstruct exactly from V218"),
    ('"source_version": 217, "target_version": 218', '"source_version": 218, "target_version": 219'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected template fragment: {old}")
    text = text.replace(old, new)
if "V217" in text:
    raise SystemExit("version migration incomplete")
target.write_text(text, encoding="utf-8", newline="\n")
print(target)
