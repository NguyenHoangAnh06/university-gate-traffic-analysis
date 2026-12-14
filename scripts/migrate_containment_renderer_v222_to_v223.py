"""Create a V223 visual review batch from the V222 containment scan."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "render_short_track_containment_review_v222_batch1.py"
TARGET = HERE / "render_short_track_containment_review_v223_batch1.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ("botsort_by_class_60_repaired_v221", "botsort_by_class_60_repaired_v222"),
    ("short_track_containment_duplicates_v221.json", "short_track_containment_duplicates_v222.json"),
    ("short_track_containment_review_v222_batch1", "short_track_containment_review_v223_batch1"),
    ("integrity.get(\"version\") != 221", "integrity.get(\"version\") != 222"),
    ("V221 integrity must pass before rendering", "V222 integrity must pass before rendering"),
    ("scan.get(\"source_version\") != 221", "scan.get(\"source_version\") != 222"),
    ('"version": 222,', '"version": 223,'),
    ('"source_version": 221,', '"source_version": 222,'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected renderer fragment: {old}")
    text = text.replace(old, new)
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
