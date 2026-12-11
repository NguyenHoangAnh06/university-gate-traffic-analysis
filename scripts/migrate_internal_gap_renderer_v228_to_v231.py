"""Create R27 against V231 and exclude the reviewed V228 R26 pairs."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "render_internal_gap_visual_review_v228_round26.py"
TARGET = HERE / "render_internal_gap_visual_review_v231_round27.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ("long_gap_reacquisition_all_classes_v228.json", "long_gap_reacquisition_all_classes_v231.json"),
    ("botsort_by_class_60_repaired_v228", "botsort_by_class_60_repaired_v231"),
    ("internal_gap_visual_review_v228_round26", "internal_gap_visual_review_v231_round27"),
    ("target_version <= 228", "target_version <= 231"),
    ('integrity.get("version") != 228', 'integrity.get("version") != 231'),
    ('"version": 228,', '"version": 231,'),
    ('"round": 26,', '"round": 27,'),
    ("Round 26", "Round 27"),
    ("V228", "V231"),
    ("rounds 1-25", "rounds 1-26"),
    ("additional_round22_25_overlap_with_older_inputs", "additional_round22_26_overlap_with_older_inputs"),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected renderer fragment: {old}")
    text = text.replace(old, new)

old = '''ADDITIONAL_REVIEW_SUMMARIES = [
    "internal_gap_visual_review_v173_round22/summary.json",
    "internal_gap_visual_review_v175_round23/summary.json",
    "internal_gap_visual_review_v223_round24/summary.json",
    "internal_gap_visual_review_v227_round25/summary.json",
]'''
new = '''ADDITIONAL_REVIEW_SUMMARIES = [
    "internal_gap_visual_review_v173_round22/summary.json",
    "internal_gap_visual_review_v175_round23/summary.json",
    "internal_gap_visual_review_v223_round24/summary.json",
    "internal_gap_visual_review_v227_round25/summary.json",
    "internal_gap_visual_review_v228_round26/summary.json",
]'''
if old not in text:
    raise SystemExit("missing expected prior-review summary list")
text = text.replace(old, new)

old = '''    if len(extra_sets) != 4:
        raise RuntimeError("Expected reviewed summaries for rounds 22 through 25")
    r22 = extra_sets["internal_gap_visual_review_v173_round22/summary.json"]
    r23 = extra_sets["internal_gap_visual_review_v175_round23/summary.json"]
    r24 = extra_sets["internal_gap_visual_review_v223_round24/summary.json"]
    r25 = extra_sets["internal_gap_visual_review_v227_round25/summary.json"]
    if len(r22 & r23) != 20 or (r22 | r23) & r24 or (r22 | r23 | r24) & r25:
        raise RuntimeError("Expected R22/R23 to share 20 pairs, with R24 and R25 disjoint")'''
new = '''    if len(extra_sets) != 5:
        raise RuntimeError("Expected reviewed summaries for rounds 22 through 26")
    r22 = extra_sets["internal_gap_visual_review_v173_round22/summary.json"]
    r23 = extra_sets["internal_gap_visual_review_v175_round23/summary.json"]
    r24 = extra_sets["internal_gap_visual_review_v223_round24/summary.json"]
    r25 = extra_sets["internal_gap_visual_review_v227_round25/summary.json"]
    r26 = extra_sets["internal_gap_visual_review_v228_round26/summary.json"]
    if len(r22 & r23) != 20 or (r22 | r23) & r24 or (r22 | r23 | r24) & r25 or (r22 | r23 | r24 | r25) & r26:
        raise RuntimeError("Expected R22/R23 to share 20 pairs; R24, R25, and R26 must be disjoint")'''
if old not in text:
    raise SystemExit("missing expected prior-review exclusion validation")
text = text.replace(old, new)
text = text.replace(
    "# V173/R22 and V175/R23 share 20 keys; R24/R25 are disjoint. Exclude all four.",
    "# V173/R22 and V175/R23 share 20 keys; R24/R25/R26 are disjoint. Exclude all five summaries."
)
text = text.replace(
    '"round22_round23_same_pair_union_count": len(r22 | r23),',
    '"round22_round23_same_pair_union_count": len(r22 | r23),\n        "round26_pair_count": len(r26),'
)
text = text.replace(
    '"round22_round23_same_pair_union_count": exclusion_metadata["round22_round23_same_pair_union_count"],',
    '"round22_round23_same_pair_union_count": exclusion_metadata["round22_round23_same_pair_union_count"],\n            "round26_pair_count": exclusion_metadata["round26_pair_count"],'
)
text = text.replace(
    "R24 and R25 batches.",
    "R24, R25, and R26 batches."
)
if "internal_gap_visual_review_v228_round26/summary.json" not in text:
    raise SystemExit("R26 summary was not added")
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
