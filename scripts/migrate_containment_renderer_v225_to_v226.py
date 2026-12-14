"""Create V226's visual containment queue from the V225 scan."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "render_short_track_containment_review_v225_batch1.py"
TARGET = HERE / "render_short_track_containment_review_v226_batch1.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ("botsort_by_class_60_repaired_v224", "botsort_by_class_60_repaired_v225"),
    ("short_track_containment_duplicates_v224.json", "short_track_containment_duplicates_v225.json"),
    ("short_track_containment_review_v225_batch1", "short_track_containment_review_v226_batch1"),
    ('integrity.get("version") != 224', 'integrity.get("version") != 225'),
    ("V224 integrity must pass before rendering", "V225 integrity must pass before rendering"),
    ('scan.get("source_version") != 224', 'scan.get("source_version") != 225'),
    ('"version": 225,', '"version": 226,'),
    ('"source_version": 224,', '"source_version": 225,'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected renderer fragment: {old}")
    text = text.replace(old, new)
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
