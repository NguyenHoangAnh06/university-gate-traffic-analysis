"""Create V225's visual containment queue from the V224 scan."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "render_short_track_containment_review_v224_batch1.py"
TARGET = HERE / "render_short_track_containment_review_v225_batch1.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ("botsort_by_class_60_repaired_v223", "botsort_by_class_60_repaired_v224"),
    ("short_track_containment_duplicates_v223.json", "short_track_containment_duplicates_v224.json"),
    ("short_track_containment_review_v224_batch1", "short_track_containment_review_v225_batch1"),
    ('integrity.get("version") != 223', 'integrity.get("version") != 224'),
    ("V223 integrity must pass before rendering", "V224 integrity must pass before rendering"),
    ('scan.get("source_version") != 223', 'scan.get("source_version") != 224'),
    ('"version": 224,', '"version": 225,'),
    ('"source_version": 223,', '"source_version": 224,'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected renderer fragment: {old}")
    text = text.replace(old, new)
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
