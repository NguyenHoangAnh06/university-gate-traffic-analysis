from pathlib import Path

source = Path(__file__).with_name("render_short_track_noise_review_v219_batch1.py")
target = Path(__file__).with_name("render_short_track_noise_review_v220_batch1.py")
text = source.read_text(encoding="utf-8")
replacements = [
    ("from V218", "from V219"),
    ('SOURCE = ROOT / "botsort_by_class_60_repaired_v218"', 'SOURCE = ROOT / "botsort_by_class_60_repaired_v219"'),
    ('AUDIT = GAP / "short_track_audit_v218.json"', 'AUDIT = GAP / "short_track_audit_v219.json"'),
    ('OUT = GAP / "short_track_noise_review_v219_batch1"', 'OUT = GAP / "short_track_noise_review_v220_batch1"'),
    ('integrity.get("version") != 218', 'integrity.get("version") != 219'),
    ('"V218 integrity audit must pass before rendering review images"', '"V219 integrity audit must pass before rendering review images"'),
    ('audit.get("version", -1)) != 218', 'audit.get("version", -1)) != 219'),
    ('"version": 219,', '"version": 220,'),
    ('"source_version": 218,', '"source_version": 219,'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected renderer fragment: {old}")
    text = text.replace(old, new)
target.write_text(text, encoding="utf-8", newline="\n")
print(target)
