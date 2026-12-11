"""Prepare the next internal-gap visual review renderer from the V175 template."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "render_internal_gap_visual_review_v175_round23.py"
TARGET = HERE / "render_internal_gap_visual_review_v223_round24.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ("long_gap_reacquisition_all_classes_v175.json", "long_gap_reacquisition_all_classes_v223.json"),
    ("botsort_by_class_60_repaired_v175", "botsort_by_class_60_repaired_v223"),
    ("internal_gap_visual_review_v175_round23", "internal_gap_visual_review_v223_round24"),
    ("target_version <= 175", "target_version <= 223"),
    ('"version": 175,', '"version": 223,'),
    ('"round": 23,', '"round": 24,'),
    ("Round 23", "Round 24"),
    ("V175", "V223"),
    ("v175", "v223"),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected renderer fragment: {old}")
    text = text.replace(old, new)
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
