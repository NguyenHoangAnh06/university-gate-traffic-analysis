"""Prepare a V227 internal-gap review renderer based on the V223/R24 template."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "render_internal_gap_visual_review_v223_round24.py"
TARGET = HERE / "render_internal_gap_visual_review_v227_round25.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ("long_gap_reacquisition_all_classes_v223.json", "long_gap_reacquisition_all_classes_v227.json"),
    ("botsort_by_class_60_repaired_v223", "botsort_by_class_60_repaired_v227"),
    ("internal_gap_visual_review_v223_round24", "internal_gap_visual_review_v227_round25"),
    ("target_version <= 223", "target_version <= 227"),
    ('integrity.get("version") != 223', 'integrity.get("version") != 227'),
    ('"version": 223,', '"version": 227,'),
    ('"round": 24,', '"round": 25,'),
    ("Round 24", "Round 25"),
    ("V223", "V227"),
    ("v223", "v227"),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected renderer fragment: {old}")
    text = text.replace(old, new)

old = '''ADDITIONAL_REVIEW_SUMMARIES = [
    "internal_gap_visual_review_v173_round22/summary.json",
    "internal_gap_visual_review_v175_round23/summary.json",
]'''
new = '''ADDITIONAL_REVIEW_SUMMARIES = [
    "internal_gap_visual_review_v173_round22/summary.json",
    "internal_gap_visual_review_v175_round23/summary.json",
    "internal_gap_visual_review_v223_round24/summary.json",
]'''
if old not in text:
    raise SystemExit("missing expected additional review summary list")
text = text.replace(old, new)

old = '''    if len(extra_sets) != 2 or len(set.intersection(*extra_sets.values())) != 20:
        raise RuntimeError("Expected V173 round 22 and V175 round 23 to share the same 20 reviewed pairs")
    extra_keys = set.union(*extra_sets.values())'''
new = '''    if len(extra_sets) != 3:
        raise RuntimeError("Expected reviewed summaries for rounds 22, 23, and 24")
    r22 = extra_sets["internal_gap_visual_review_v173_round22/summary.json"]
    r23 = extra_sets["internal_gap_visual_review_v175_round23/summary.json"]
    r24 = extra_sets["internal_gap_visual_review_v223_round24/summary.json"]
    if len(r22 & r23) != 20 or (r22 | r23) & r24:
        raise RuntimeError("Expected R22/R23 to share 20 pairs and R24 to be disjoint")
    extra_keys = set.union(*extra_sets.values())'''
if old not in text:
    raise SystemExit("missing expected additional review validation")
text = text.replace(old, new)
text = text.replace(
    "# V173 Round 22 and V175 Round 23 rendered the exact same 20 pair keys.\n    # Exclude their union once so this new pass cannot repeat those views.",
    "# V173 Round 22 and V175 Round 23 rendered the same 20 pair keys; R24\n    # is disjoint. Exclude all three rounds so the new pass cannot repeat them."
)
text = text.replace(
    "if len(round_sets) != 21:",
    "if len(round_sets) != 21:"
)
text = text.replace(
    "through rounds 1-23, legacy/archive reviews",
    "through rounds 1-24, legacy/archive reviews"
)
text = text.replace(
    "The V173/R22 and V175/R23 summaries contain the same 20 pairs; their union is excluded once.",
    "The V173/R22 and V175/R23 summaries contain the same 20 pairs; their union is excluded once, along with the disjoint R24 batch."
)
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
