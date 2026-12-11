from pathlib import Path

path = Path(__file__).resolve().parents[1] / "review" / "tracker_all13" / "tracking_progress.md"
existing = path.read_bytes()
heading = b"## V220 sparse-track cleanup / V221 review queue"
if heading in existing:
    raise SystemExit("Progress section already exists; refusing to append twice")
section = """

## V220 sparse-track cleanup / V221 review queue
- Three independent read-only reviews and root cross-check examined the 52 V220 tracklets, with neighboring source frames and same-frame overlaps. Removed 27 exact rows from 15 tracklets; 37 candidates stayed HOLD. Confirmed errors covered the recurring HUST001 fixed gate fascia, duplicate car/motorcycle/person fragments, motorcycle/person class confusions, mounted-rider person boxes, and person false positives on roadside structures. A real motorcycle clipped by the NEU002 frame edge was explicitly retained.
- V220 integrity passed across 13 videos / 26,667 frames: 2,162,494 -> 2,162,467 detections. Only the adjudicated rows changed; all other boxes and frame metadata reconstruct exactly from V219. [V220 integrity](botsort_by_class_60_repaired_v220/integrity_audit.json); [outcomes](gap_redetection_review/short_track_noise_review_v220_batch1/review_outcomes.json); [decision](gap_redetection_review/short_track_sparse_noise_decision_v220.json); [apply script](../../scripts/apply_short_track_noise_repairs_v220.py).
- Confirmed exact-row removals across V216-V220 total 125. V220 inventory: 9,089 short tracklets / 24,479 boxes; geometric screens still report zero duplicate or invalid-box flags and do not replace visual review. [V220 sparse audit](gap_redetection_review/short_track_audit_v220.json).
- V221 is being prepared from V220; the next visual batch will keep all 13 videos in scope and slightly relax the per-video review cap to fill the 60-track batch where eligible candidates allow. No V221 labels have changed. [V220 review batch](gap_redetection_review/short_track_noise_review_v220_batch1/).
"""
with path.open("ab") as stream:
    stream.write(section.replace("\n", "\r\n").encode("utf-8"))
print(path)
