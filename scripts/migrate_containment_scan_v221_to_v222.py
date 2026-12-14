"""Create the next containment scan from the verified V222 labels."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "scan_sparse_containment_duplicates_v221.py"
TARGET = HERE / "scan_sparse_containment_duplicates_v222.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ("botsort_by_class_60_repaired_v221", "botsort_by_class_60_repaired_v222"),
    ("short_track_containment_duplicates_v221.json", "short_track_containment_duplicates_v222.json"),
    ('"source_version": 221,', '"source_version": 222,'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected scan fragment: {old}")
    text = text.replace(old, new)
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
