from pathlib import Path

source = Path(__file__).with_name("render_short_track_noise_review_v220_batch1.py")
target = Path(__file__).with_name("render_short_track_noise_review_v221_batch1.py")
text = source.read_text(encoding="utf-8")
replacements = [
    ('"""Render a class-balanced batch of short-track candidates from V219."""', '"""Render a class-balanced batch of short-track candidates from V220."""'),
    ('SOURCE = ROOT / "botsort_by_class_60_repaired_v219"', 'SOURCE = ROOT / "botsort_by_class_60_repaired_v220"'),
    ('AUDIT = GAP / "short_track_audit_v219.json"', 'AUDIT = GAP / "short_track_audit_v220.json"'),
    ('OUT = GAP / "short_track_noise_review_v220_batch1"', 'OUT = GAP / "short_track_noise_review_v221_batch1"'),
    ('integrity.get("version") != 219', 'integrity.get("version") != 220'),
    ('V219 integrity audit must pass before rendering review images', 'V220 integrity audit must pass before rendering review images'),
    ('audit.get("version", -1)) != 219', 'audit.get("version", -1)) != 220'),
    ('Short-track audit is not from V219', 'Short-track audit is not from V220'),
    ('"version": 220,', '"version": 221,'),
    ('"source_version": 219,', '"source_version": 220,'),
    ('max_per_video = 8', 'max_per_video = 10'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected renderer fragment: {old}")
    text = text.replace(old, new)
target.write_text(text, encoding="utf-8", newline="\n")
print(target)
