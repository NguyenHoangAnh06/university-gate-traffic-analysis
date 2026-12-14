from pathlib import Path

source = Path(__file__).with_name("apply_short_track_noise_repairs_v220.py")
target = Path(__file__).with_name("apply_short_track_noise_repairs_v221.py")
text = source.read_text(encoding="utf-8")
replacements = [
    ("V220's sparse-track review", "V221's sparse-track review"),
    ('SOURCE = ROOT / "botsort_by_class_60_repaired_v219"', 'SOURCE = ROOT / "botsort_by_class_60_repaired_v220"'),
    ('OUTPUT = ROOT / "botsort_by_class_60_repaired_v220"', 'OUTPUT = ROOT / "botsort_by_class_60_repaired_v221"'),
    ('STAGING = ROOT / "botsort_by_class_60_repaired_v220.partial"', 'STAGING = ROOT / "botsort_by_class_60_repaired_v221.partial"'),
    ('short_track_noise_review_v220_batch1', 'short_track_noise_review_v221_batch1'),
    ('short_track_sparse_noise_decision_v220.json', 'short_track_sparse_noise_decision_v221.json'),
    ('"V220 output/staging/decision exists; refusing to overwrite"', '"V221 output/staging/decision exists; refusing to overwrite"'),
    ('parent.get("version") != 219', 'parent.get("version") != 220'),
    ('"V219 integrity must pass before applying V220"', '"V220 integrity must pass before applying V221"'),
    ('outcomes.get("adjudication_source_version") != 219 or outcomes.get("target_label_version") != 220', 'outcomes.get("adjudication_source_version") != 220 or outcomes.get("target_label_version") != 221'),
    ('"Unexpected V219 outcome versions"', '"Unexpected V220 outcome versions"'),
    ('len(outcomes.get("reviewed_outcomes", [])) != 52', 'len(outcomes.get("reviewed_outcomes", [])) != 50'),
    ('"Expected exactly the 52 rendered candidates to be adjudicated"', '"Expected exactly the 50 rendered candidates to be adjudicated"'),
    ('len(tracked_remove) != 27', 'len(tracked_remove) != 18'),
    ('Unexpected V220 removal targets', 'Unexpected V221 removal targets'),
    ('(frames, input_boxes) != (26667, 2162494)', '(frames, input_boxes) != (26667, 2162467)'),
    ('Unexpected V219 totals', 'Unexpected V220 totals'),
    ('Unexpected V220 output total', 'Unexpected V221 output total'),
    ('"version": 220, "parent_version": 219', '"version": 221, "parent_version": 220'),
    ('only exact root-adjudicated V219 short-track rows were removed', 'only exact root-adjudicated V220 short-track rows were removed'),
    ('all untouched detections and frame metadata reconstruct exactly from V219', 'all untouched detections and frame metadata reconstruct exactly from V220'),
    ('"source_version": 219, "target_version": 220', '"source_version": 220, "target_version": 221'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected template fragment: {old}")
    text = text.replace(old, new)
if "V219" in text:
    raise SystemExit("version migration incomplete")
target.write_text(text, encoding="utf-8", newline="\n")
print(target)
