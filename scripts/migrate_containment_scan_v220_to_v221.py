from pathlib import Path

source = Path(__file__).with_name("scan_sparse_containment_duplicates_v220.py")
target = Path(__file__).with_name("scan_sparse_containment_duplicates_v221.py")
text = source.read_text(encoding="utf-8")
replacements = [
    ('botsort_by_class_60_repaired_v220', 'botsort_by_class_60_repaired_v221'),
    ('short_track_containment_duplicates_v220.json', 'short_track_containment_duplicates_v221.json'),
    ('EXCLUDE_BATCH = "short_track_noise_review_v221_batch1"', 'EXCLUDE_BATCH = "__exclude_no_completed_batch__"'),
    ('"source_version": 220,', '"source_version": 221,'),
]
for old, new in replacements:
    if old not in text:
        raise SystemExit(f"missing expected scan fragment: {old}")
    text = text.replace(old, new)
target.write_text(text, encoding="utf-8", newline="\n")
print(target)
