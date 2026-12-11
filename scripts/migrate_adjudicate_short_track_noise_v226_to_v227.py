"""Create conservative V227 outcomes from the reviewed broad 1-5-box batch."""
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "adjudicate_short_track_noise_v221.py"
TARGET = HERE / "adjudicate_short_track_noise_v227.py"
text = SOURCE.read_text(encoding="utf-8")
replacements = [
    ('"Record conservative, cross-checked visual decisions for V221 sparse tracks."', '"Record conservative, cross-checked visual decisions for V227 sparse tracks."'),
    ('"short_track_noise_review_v221_batch1"', '"short_track_noise_review_v227_batch1"'),
    ('len(candidates) != 50', 'len(candidates) != 50'),
    ('Expected exactly 50 rendered candidates', 'Expected exactly 50 rendered candidates'),
    ('(counts["REMOVE_TRACKED"], counts["PARTIAL_REMOVE_TRACKED"], counts["HOLD"], removed_rows) != (10, 1, 39, 18)', '(counts["REMOVE_TRACKED"], counts["PARTIAL_REMOVE_TRACKED"], counts["HOLD"], removed_rows) != (1, 0, 49, 1)'),
    ('"selection_source_version": 220', '"selection_source_version": 226'),
    ('"adjudication_source_version": 220', '"adjudication_source_version": 226'),
    ('"target_label_version": 221', '"target_label_version": 227'),
    ('"reviewed_tracklet_count": 50', '"reviewed_tracklet_count": 50'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected adjudicator fragment: {old}")
    text = text.replace(old, new)
start = text.index("REMOVE = {")
end = text.index("\n\nHOLD_EVIDENCE", start)
decision_block = '''REMOVE = {
    28: (28086, [944], "The person box [1094,393.5,1106,424] lies on static foliage/facade structure. Neighboring source frames f942-f946 show no person at that location; visible people are elsewhere. Remove only the single background false-positive row."),
}'''
text = text[:start] + decision_block + text[end:]
text = text.replace(
    '"Root reviewed all five contact pages and focus sequences; three independent read-only reviewers inspected separate ranges. '
    'Root cross-checked proposed rows against neighboring source frames and exact same-frame overlaps. This pass prioritized 1-5-box tracklets across all 13 videos. '
    'Track length/confidence alone was never a deletion rule. Ambiguous rider/vehicle, edge, and occlusion overlaps remain HOLD; a real motorcycle clipped at the top edge was retained. '
    'Mounted riders are not separate pedestrians; bicycles remain out of scope. Exact-row repairs are pseudo-label cleanup, not ground truth."',
    '"Three read-only reviewers inspected disjoint ranges and root cross-checked the only proposed removal against raw neighboring frames. '
    'The V227 batch ranked 1-5-box tracks by duration, confidence, box size, and edge position; those signals only set review priority. '
    'Only hust_003 person ID28086 at f944 was confirmed on static background. The other 49 candidates remain HOLD because they may be real, partially occluded, or class-ambiguous objects. '
    'Exact-row cleanup remains pseudo-label correction, not ground truth."',
)
if TARGET.exists():
    raise FileExistsError(f"Refusing to overwrite {TARGET}")
TARGET.write_text(text, encoding="utf-8", newline="\n")
print(TARGET)
