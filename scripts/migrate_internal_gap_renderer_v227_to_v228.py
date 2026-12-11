"""Create R26 from the R25 template, adding R25 cases to exclusions."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "render_internal_gap_visual_review_v227_round25.py"
TARGET = HERE / "render_internal_gap_visual_review_v228_round26.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ("long_gap_reacquisition_all_classes_v227.json", "long_gap_reacquisition_all_classes_v228.json"),
    ("botsort_by_class_60_repaired_v227", "botsort_by_class_60_repaired_v228"),
    ("internal_gap_visual_review_v227_round25", "internal_gap_visual_review_v228_round26"),
    ("target_version <= 227", "target_version <= 228"),
    ('integrity.get("version") != 227', 'integrity.get("version") != 228'),
    ('"version": 227,', '"version": 228,'),
    ('"round": 25,', '"round": 26,'),
    ("Round 25", "Round 26"),
    ("V227", "V228"),
    ("v227", "v228"),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected renderer fragment: {old}")
    text = text.replace(old, new)

old = '''ADDITIONAL_REVIEW_SUMMARIES = [
    "internal_gap_visual_review_v173_round22/summary.json",
    "internal_gap_visual_review_v175_round23/summary.json",
    "internal_gap_visual_review_v223_round24/summary.json",
]'''
new = '''ADDITIONAL_REVIEW_SUMMARIES = [
    "internal_gap_visual_review_v173_round22/summary.json",
    "internal_gap_visual_review_v175_round23/summary.json",
    "internal_gap_visual_review_v223_round24/summary.json",
    "internal_gap_visual_review_v227_round25/summary.json",
]'''
if old not in text:
    raise SystemExit("missing expected additional review summary list")
text = text.replace(old, new)

old = '''    if len(extra_sets) != 3:
        raise RuntimeError("Expected reviewed summaries for rounds 22, 23, and 24")
    r22 = extra_sets["internal_gap_visual_review_v173_round22/summary.json"]
    r23 = extra_sets["internal_gap_visual_review_v175_round23/summary.json"]
    r24 = extra_sets["internal_gap_visual_review_v223_round24/summary.json"]
    if len(r22 & r23) != 20 or (r22 | r23) & r24:
        raise RuntimeError("Expected R22/R23 to share 20 pairs and R24 to be disjoint")
    extra_keys = set.union(*extra_sets.values())'''
new = '''    if len(extra_sets) != 4:
        raise RuntimeError("Expected reviewed summaries for rounds 22 through 25")
    r22 = extra_sets["internal_gap_visual_review_v173_round22/summary.json"]
    r23 = extra_sets["internal_gap_visual_review_v175_round23/summary.json"]
    r24 = extra_sets["internal_gap_visual_review_v223_round24/summary.json"]
    r25 = extra_sets["internal_gap_visual_review_v227_round25/summary.json"]
    if len(r22 & r23) != 20 or (r22 | r23) & r24 or (r22 | r23 | r24) & r25:
        raise RuntimeError("Expected R22/R23 to share 20 pairs, with R24 and R25 disjoint")
    extra_keys = set.union(*extra_sets.values())'''
if old not in text:
    raise SystemExit("missing expected additional review validation")
text = text.replace(old, new)
text = text.replace(
    "# V173 Round 22 and V175 Round 23 rendered the same 20 pair keys; R24\n    # is disjoint. Exclude all three rounds so the new pass cannot repeat them.",
    "# V173/R22 and V175/R23 share 20 keys; R24/R25 are disjoint. Exclude all four."
)
text = text.replace(
    '"additional_reviewed_pairs_unique": len(extra_keys),',
    '"round22_round23_same_pair_union_count": len(r22 | r23),\n        "additional_reviewed_pairs_unique": len(extra_keys),'
)
text = text.replace(
    '"round22_round23_same_pair_union_count": exclusion_metadata["additional_reviewed_pairs_unique"],',
    '"round22_round23_same_pair_union_count": exclusion_metadata["round22_round23_same_pair_union_count"],'
)
text = text.replace("rounds 1-23, legacy/archive reviews", "rounds 1-25, legacy/archive reviews")
text = text.replace("round22_round23_overlap_with_older_inputs", "additional_round22_25_overlap_with_older_inputs")
text = text.replace(
    "rounds 1-24, legacy/archive reviews",
    "rounds 1-25, legacy/archive reviews"
)
text = text.replace(
    "through rounds 1-24, legacy/archive reviews",
    "through rounds 1-25, legacy/archive reviews"
)
text = text.replace(
    "The V173/R22 and V175/R23 summaries contain the same 20 pairs; their union is excluded once, along with the disjoint R24 batch.",
    "The V173/R22 and V175/R23 summaries contain the same 20 pairs; their union is excluded once, together with the disjoint R24 and R25 batches."
)
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
