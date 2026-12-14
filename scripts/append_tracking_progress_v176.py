from pathlib import Path
path=Path(__file__).resolve().parents[1]/'review'/'tracker_all13'/'tracking_progress.md'
header='## V176 short-track and fixed-background review / V176 data'
entry='''

## V176 short-track and fixed-background review / V176 data
- Reviewed 20 new risk-ranked 1-5-box tracklets with source frames, enlarged crops and adjacent-frame context. Three sampled tracklets were confirmed false: HUCE003 motorcycle ID11083 on a white-car seam (3 rows), NEU001 truck ID298 on the fixed kiosk (2 rows), and HUST003 bicycle ID713 on a fixed sign graphic (1 row). Uncertain small/occluded candidates were retained; the disputed HUST003 motorcycle near parked bikes remains HOLD.
- A conservative recurring-panel whitelist removed 76 truck/bus rows on the NEU001 kiosk, including two identical-box class hypotheses at f542. It excludes the disputed f260/f261 edge clips, truck ID322 rows, the wider f296 box overlapping pedestrians, and all non-truck/bus classes.
- V176 integrity passed: 13 videos / 26,667 canonical frames; 2,163,963 -> 2,163,883 boxes, exactly 80 exact rows removed in 78 video-frame pairs. All other rows, IDs, classes, confidences, coordinates and metadata match V175. [V176 audit](botsort_by_class_60_repaired_v176/integrity_audit.json); [decision](gap_redetection_review/short_track_noise_decision_v176.json); [review evidence](gap_redetection_review/short_track_noise_review_v176_batch1/).
- Refreshed 1-5-box inventory: 9,338 tracks / 25,029 boxes; zero same-class duplicate candidates, untracked duplicates or invalid boxes under the existing audit rule. This is still prioritized sampling, not exhaustive review. [V176 short-track audit](gap_redetection_review/short_track_audit_v176.json).
- A new 20-track V177 short-track batch is rendering from V176 with previously reviewed tracklets excluded.
'''
text=path.read_text(encoding='utf-8')
if header in text: raise FileExistsError('V176 progress section already exists')
with path.open('a',encoding='utf-8',newline='\n') as f: f.write(entry)
print('Appended V176 progress entry')
