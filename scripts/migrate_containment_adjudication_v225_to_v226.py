"""Create V226's exact short-track adjudication from its reviewed batch."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "adjudicate_sparse_containment_v225.py"
TARGET = HERE / "adjudicate_sparse_containment_v226.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ('"Record conservative visual decisions for the V225 containment batch."', '"Record conservative visual decisions for the V226 containment batch."'),
    ('"botsort_by_class_60_repaired_v224"', '"botsort_by_class_60_repaired_v225"'),
    ('"short_track_containment_review_v225_batch1"', '"short_track_containment_review_v226_batch1"'),
    ('integrity.get("version") != 224', 'integrity.get("version") != 225'),
    ('V224 integrity must pass before adjudicating V225', 'V225 integrity must pass before adjudicating V226'),
    ('summary.get("source_version") != 224 or summary.get("version") != 225', 'summary.get("source_version") != 225 or summary.get("version") != 226'),
    ('len(candidates) != 28 or summary.get("review_candidates") != 28', 'len(candidates) != 12 or summary.get("review_candidates") != 12'),
    ('Expected the exact rendered batch of 28', 'Expected the exact rendered batch of 12'),
    ('(counts["REMOVE_TRACKED"], counts["PARTIAL_REMOVE_TRACKED"], counts["HOLD"], removed_rows) != (16, 0, 12, 35)', '(counts["REMOVE_TRACKED"], counts["PARTIAL_REMOVE_TRACKED"], counts["HOLD"], removed_rows) != (8, 0, 4, 12)'),
    ('"selection_source_version": 224', '"selection_source_version": 225'),
    ('"adjudication_source_version": 224', '"adjudication_source_version": 225'),
    ('"target_label_version": 225', '"target_label_version": 226'),
    ('"reviewed_tracklet_count": 28', '"reviewed_tracklet_count": 12'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected adjudicator fragment: {old}")
    text = text.replace(old, new)

start = text.index("REMOVE = {")
end = text.index("\n\n\ndef box_area", start)
decision_block = '''REMOVE = {
    1: (33793, 31825, [832, 833], "motorcycle"),
    2: (72175, 71095, [1792], "motorcycle"),
    4: (61237, 60565, [1560], "motorcycle"),
    7: (104784, 101496, [1682, 1683], "person"),
    9: (17592, 17028, [319], "person"),
    10: (105588, 105522, [1693], "person"),
    11: (43854, 39006, [734, 735], "person"),
    12: (39672, 38274, [676, 677], "person"),
}
PRESERVE = {}
'''
text = text[:start] + decision_block + text[end:]
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
