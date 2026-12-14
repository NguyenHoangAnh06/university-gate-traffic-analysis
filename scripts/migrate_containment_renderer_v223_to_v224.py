"""Create V224's visual containment queue from the V223 scan."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "render_short_track_containment_review_v223_batch1.py"
TARGET = HERE / "render_short_track_containment_review_v224_batch1.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ("botsort_by_class_60_repaired_v222", "botsort_by_class_60_repaired_v223"),
    ("short_track_containment_duplicates_v222.json", "short_track_containment_duplicates_v223.json"),
    ("short_track_containment_review_v223_batch1", "short_track_containment_review_v224_batch1"),
    ("integrity.get(\"version\") != 222", "integrity.get(\"version\") != 223"),
    ("V222 integrity must pass before rendering", "V223 integrity must pass before rendering"),
    ("scan.get(\"source_version\") != 222", "scan.get(\"source_version\") != 223"),
    ('"version": 223,', '"version": 224,'),
    ('"source_version": 222,', '"source_version": 223,'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected renderer fragment: {old}")
    text = text.replace(old, new)
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
