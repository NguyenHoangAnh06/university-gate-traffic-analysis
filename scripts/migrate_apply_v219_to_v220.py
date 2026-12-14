from pathlib import Path

source = Path(__file__).with_name("apply_short_track_noise_repairs_v219.py")
target = Path(__file__).with_name("apply_short_track_noise_repairs_v220.py")
text = source.read_text(encoding="utf-8")
replacements = [
    ("V219's sparse-track review", "V220's sparse-track review"),
    ('SOURCE = ROOT / "botsort_by_class_60_repaired_v218"', 'SOURCE = ROOT / "botsort_by_class_60_repaired_v219"'),
    ('OUTPUT = ROOT / "botsort_by_class_60_repaired_v219"', 'OUTPUT = ROOT / "botsort_by_class_60_repaired_v220"'),
    ('STAGING = ROOT / "botsort_by_class_60_repaired_v219.partial"', 'STAGING = ROOT / "botsort_by_class_60_repaired_v220.partial"'),
    ('short_track_noise_review_v219_batch1', 'short_track_noise_review_v220_batch1'),
    ('short_track_sparse_noise_decision_v219.json', 'short_track_sparse_noise_decision_v220.json'),
    ('"V219 output/staging/decision exists; refusing to overwrite"', '"V220 output/staging/decision exists; refusing to overwrite"'),
    ('parent.get("version") != 218', 'parent.get("version") != 219'),
    ('"V218 integrity must pass before applying V219"', '"V219 integrity must pass before applying V220"'),
    ('outcomes.get("adjudication_source_version") != 218 or outcomes.get("target_label_version") != 219', 'outcomes.get("adjudication_source_version") != 219 or outcomes.get("target_label_version") != 220'),
    ('"Unexpected V218 outcome versions"', '"Unexpected V219 outcome versions"'),
    ('len(outcomes.get("reviewed_outcomes", [])) != 60', 'len(outcomes.get("reviewed_outcomes", [])) != 52'),
    ('"Expected exactly 60 adjudicated short tracklets"', '"Expected exactly the 52 rendered candidates to be adjudicated"'),
    ('len(tracked_remove) != 15', 'len(tracked_remove) != 27'),
    ('Unexpected V219 removal targets', 'Unexpected V220 removal targets'),
    ('(frames, input_boxes) != (26667, 2162509)', '(frames, input_boxes) != (26667, 2162494)'),
    ('Unexpected V218 totals', 'Unexpected V219 totals'),
    ('Unexpected V219 output total', 'Unexpected V220 output total'),
    ('"version": 219, "parent_version": 218', '"version": 220, "parent_version": 219'),
    ('"only exact root-adjudicated V218 short-track rows were removed"', '"only exact root-adjudicated V219 short-track rows were removed"'),
    ('"all untouched detections and frame metadata reconstruct exactly from V218"', '"all untouched detections and frame metadata reconstruct exactly from V219"'),
    ('"source_version": 218, "target_version": 219', '"source_version": 219, "target_version": 220'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected template fragment: {old}")
    text = text.replace(old, new)
if "V218" in text:
    raise SystemExit("version migration incomplete")
target.write_text(text, encoding="utf-8", newline="\n")
print(target)
