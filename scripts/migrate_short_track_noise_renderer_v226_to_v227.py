"""Create a broad 1-5-box risk-ranked review batch from V226."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "render_short_track_noise_review_v221_batch1.py"
TARGET = HERE / "render_short_track_noise_review_v227_batch1.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ("botsort_by_class_60_repaired_v220", "botsort_by_class_60_repaired_v226"),
    ("short_track_audit_v220.json", "short_track_audit_v226.json"),
    ("short_track_noise_review_v221_batch1", "short_track_noise_review_v227_batch1"),
    ('integrity.get("version") != 220', 'integrity.get("version") != 226'),
    ("V220 integrity audit must pass before rendering review images", "V226 integrity audit must pass before rendering review images"),
    ('audit.get("version", -1)) != 220', 'audit.get("version", -1)) != 226'),
    ('"version": 221,', '"version": 227,'),
    ('"source_version": 220,', '"source_version": 226,'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected broad-review renderer fragment: {old}")
    text = text.replace(old, new)
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
