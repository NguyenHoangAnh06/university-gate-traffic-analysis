"""Create V225's exact short-track adjudication from its reviewed batch."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "adjudicate_sparse_containment_v224.py"
TARGET = HERE / "adjudicate_sparse_containment_v225.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ('"Record conservative visual decisions for the V224 containment batch."', '"Record conservative visual decisions for the V225 containment batch."'),
    ('"botsort_by_class_60_repaired_v223"', '"botsort_by_class_60_repaired_v224"'),
    ('"short_track_containment_review_v224_batch1"', '"short_track_containment_review_v225_batch1"'),
    ('integrity.get("version") != 223', 'integrity.get("version") != 224'),
    ('V223 integrity must pass before adjudicating V224', 'V224 integrity must pass before adjudicating V225'),
    ('summary.get("source_version") != 223 or summary.get("version") != 224', 'summary.get("source_version") != 224 or summary.get("version") != 225'),
    ('len(candidates) != 39 or summary.get("review_candidates") != 39', 'len(candidates) != 28 or summary.get("review_candidates") != 28'),
    ('Expected the exact rendered batch of 39', 'Expected the exact rendered batch of 28'),
    ('(counts["REMOVE_TRACKED"], counts["PARTIAL_REMOVE_TRACKED"], counts["HOLD"], removed_rows) != (21, 0, 18, 53)', '(counts["REMOVE_TRACKED"], counts["PARTIAL_REMOVE_TRACKED"], counts["HOLD"], removed_rows) != (16, 0, 12, 35)'),
    ('"selection_source_version": 223', '"selection_source_version": 224'),
    ('"adjudication_source_version": 223', '"adjudication_source_version": 224'),
    ('"target_label_version": 224', '"target_label_version": 225'),
    ('"reviewed_tracklet_count": 39', '"reviewed_tracklet_count": 28'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected adjudicator fragment: {old}")
    text = text.replace(old, new)

start = text.index("REMOVE = {")
end = text.index("\n\n\ndef box_area", start)
decision_block = '''REMOVE = {
    2: (63925, 61717, [1621, 1622, 1623], "motorcycle"),
    6: (83197, 76705, [1777], "motorcycle"),
    7: (41485, 40921, [992, 993, 994, 995, 996], "motorcycle"),
    8: (31495, 28213, [777], "motorcycle"),
    9: (84721, 83761, [1807, 1808], "motorcycle"),
    10: (51445, 50227, [1190], "motorcycle"),
    11: (38365, 36793, [937], "motorcycle"),
    12: (56029, 55945, [1246, 1247, 1248, 1249], "motorcycle"),
    14: (40753, 39229, [1001], "motorcycle"),
    16: (4711, 2239, [102, 103], "motorcycle"),
    17: (37249, 34963, [913], "motorcycle"),
    18: (493, 163, [6], "motorcycle"),
    22: (72630, 72384, [1562, 1563], "person"),
    23: (97116, 94566, [1613, 1614, 1615, 1616], "person"),
    25: (21948, 18552, [365, 366, 367, 368, 369], "person"),
    27: (60570, 59316, [942], "person"),
}
PRESERVE = {}
'''
text = text[:start] + decision_block + text[end:]
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
