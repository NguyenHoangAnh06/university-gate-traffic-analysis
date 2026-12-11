from pathlib import Path

path = Path(__file__).resolve().parents[1] / "review" / "tracker_all13" / "tracking_progress.md"
existing = path.read_bytes()
heading = b"## V216-V219 sparse-track cleanup / V220 review queue"
if heading in existing:
    raise SystemExit("Progress section already exists; refusing to append twice")
section = """

## V216-V219 sparse-track cleanup / V220 review queue
- Continued visual review of 60 new 1-5-box tracklets per batch across the 13 videos. V216 removed 32 rows, V217 removed 15, and V218 removed 36; ambiguous edge, occlusion, and structure-adjacent objects stayed on HOLD. Each version was applied as exact-row edits and passed 13-video / 26,667-frame reconstruction integrity.
- V219 reviewed 60 additional candidates: 8 tracklets / 15 exact rows removed, 52 held. A recurring HUST001 fixed gate-fascia false `car` hit was confirmed at f170-173 and f1055-1058, matching a prior V218 false track at f1683-1686. Other removals were confirmed duplicate sub-boxes, a wrong-class motorcycle box over a car, and rider/person duplicates. V219 integrity passed: 2,162,509 -> 2,162,494 detections; no untouched row or frame metadata changed. [V219 integrity](botsort_by_class_60_repaired_v219/integrity_audit.json); [outcomes](gap_redetection_review/short_track_noise_review_v219_batch1/review_outcomes.json); [decision](gap_redetection_review/short_track_sparse_noise_decision_v219.json); [apply script](../../scripts/apply_short_track_noise_repairs_v219.py).
- The confirmed exact-row removals across V216-V219 total 98. The refreshed V219 inventory contains 9,104 short tracklets / 24,506 boxes; automatic geometry screens report zero duplicate or invalid-box flags, which does not establish semantic correctness. [V219 sparse audit](gap_redetection_review/short_track_audit_v219.json).
- Rendered V220 for further visual review: 52 new candidates (12 car, 20 motorcycle, 20 person) across all 13 videos and 319 source-context frames. The batch is smaller than 60 because the current class/video caps leave no further eligible slots. No V220 labels have been changed. [V220 batch](gap_redetection_review/short_track_noise_review_v220_batch1/).
"""
with path.open("ab") as stream:
    stream.write(section.replace("\n", "\r\n").encode("utf-8"))
print(path)
