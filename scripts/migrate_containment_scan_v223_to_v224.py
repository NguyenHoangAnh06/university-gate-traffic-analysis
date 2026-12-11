"""Create the next containment scan from the verified V224 labels."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "scan_sparse_containment_duplicates_v223.py"
TARGET = HERE / "scan_sparse_containment_duplicates_v224.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ("botsort_by_class_60_repaired_v223", "botsort_by_class_60_repaired_v224"),
    ("short_track_containment_duplicates_v223.json", "short_track_containment_duplicates_v224.json"),
    ('"source_version": 223,', '"source_version": 224,'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected scan fragment: {old}")
    text = text.replace(old, new)
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
