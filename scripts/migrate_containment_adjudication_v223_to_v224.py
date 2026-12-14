"""Create V224's exact short-track adjudication from the reviewed batch."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "adjudicate_sparse_containment_v223.py"
TARGET = HERE / "adjudicate_sparse_containment_v224.py"
text = SOURCE.read_text(encoding="utf-8")

replacements = [
    ('"Record conservative visual decisions for the V223 containment batch."', '"Record conservative visual decisions for the V224 containment batch."'),
    ('"botsort_by_class_60_repaired_v222"', '"botsort_by_class_60_repaired_v223"'),
    ('"short_track_containment_review_v223_batch1"', '"short_track_containment_review_v224_batch1"'),
    ('integrity.get("version") != 222', 'integrity.get("version") != 223'),
    ('V222 integrity must pass before adjudicating V223', 'V223 integrity must pass before adjudicating V224'),
    ('summary.get("source_version") != 222 or summary.get("version") != 223', 'summary.get("source_version") != 223 or summary.get("version") != 224'),
    ('len(candidates) != 48 or summary.get("review_candidates") != 48', 'len(candidates) != 39 or summary.get("review_candidates") != 39'),
    ('Expected the exact rendered batch of 48', 'Expected the exact rendered batch of 39'),
    ('(counts["REMOVE_TRACKED"], counts["PARTIAL_REMOVE_TRACKED"], counts["HOLD"], removed_rows) != (22, 1, 25, 59)', '(counts["REMOVE_TRACKED"], counts["PARTIAL_REMOVE_TRACKED"], counts["HOLD"], removed_rows) != (21, 0, 18, 53)'),
    ('"selection_source_version": 222', '"selection_source_version": 223'),
    ('"adjudication_source_version": 222', '"adjudication_source_version": 223'),
    ('"target_label_version": 223', '"target_label_version": 224'),
    ('"reviewed_tracklet_count": 48', '"reviewed_tracklet_count": 39'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected adjudicator fragment: {old}")
    text = text.replace(old, new)

start = text.index("REMOVE = {")
end = text.index("\n\n\ndef box_area", start)
decision_block = '''REMOVE = {
    1: (77809, 76975, [1734], "motorcycle"),
    2: (72169, 71989, [1791, 1792], "motorcycle"),
    3: (46705, 45457, [1019], "motorcycle"),
    5: (66733, 63829, [2000], "motorcycle"),
    8: (13837, 13849, [317, 318], "motorcycle"),
    12: (43321, 42349, [1104, 1105], "motorcycle"),
    13: (47029, 42805, [1025, 1026], "motorcycle"),
    16: (112702, 64159, [1441, 1442], "motorcycle"),
    17: (20401, 16231, [443, 444, 445], "motorcycle"),
    18: (51511, 50683, [1131, 1132, 1133, 1134, 1135], "motorcycle"),
    22: (9961, 8377, [207, 208, 209, 210, 211], "motorcycle"),
    25: (5719, 769, [74, 75], "motorcycle"),
    27: (73153, 69331, [1629, 1630, 1631, 1675], "motorcycle"),
    30: (20209, 17785, [529], "motorcycle"),
    32: (83400, 83232, [1383, 1384, 1385, 1386, 1387], "person"),
    34: (79248, 79062, [1734, 1735, 1736], "person"),
    35: (76368, 76194, [1668, 1669], "person"),
    36: (26712, 20442, [556], "person"),
    37: (9708, 6102, [247, 248, 249], "person"),
    38: (80562, 74658, [1772, 1773], "person"),
    39: (38556, 35460, [779, 780, 781, 782], "person"),
}
PRESERVE = {}
'''
text = text[:start] + decision_block + text[end:]
text = text.replace(
    '"Three independent read-only reviewers inspected disjoint ranges; root cross-checked all proposed removals. '
    'Only visually confirmed same-object duplicate sub-box rows were selected. Candidate #43 frame 922 remains '
    'because its longer keeper has no same-frame detection; other ambiguous cases are HOLD. This is pseudo-label cleanup, not ground truth."',
    '"Three read-only reviewers inspected disjoint ranges and root independently cross-checked every proposed removal. '
    'Only visually confirmed same-object duplicate sub-box rows were selected; all ambiguous candidates remain HOLD. '
    'This is pseudo-label cleanup, not ground truth."',
)

if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
