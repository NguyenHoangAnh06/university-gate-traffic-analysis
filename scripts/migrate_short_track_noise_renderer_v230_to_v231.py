"""Create the next 1-5-box review batch from V231 labels."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "render_short_track_noise_review_v230_batch1.py"
TARGET = HERE / "render_short_track_noise_review_v231_batch1.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ("botsort_by_class_60_repaired_v229", "botsort_by_class_60_repaired_v231"),
    ("short_track_audit_v229.json", "short_track_audit_v231.json"),
    ("short_track_noise_review_v230_batch1", "short_track_noise_review_v231_batch1"),
    ('integrity.get("version") != 229', 'integrity.get("version") != 231'),
    ("V229 integrity audit must pass before rendering review images", "V231 integrity audit must pass before rendering review images"),
    ('audit.get("version", -1)) != 229', 'audit.get("version", -1)) != 231'),
    ('"version": 230,', '"version": 231,'),
    ('"source_version": 229,', '"source_version": 231,'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected renderer fragment: {old}")
    text = text.replace(old, new)
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
