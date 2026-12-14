"""Update short-track progress while preserving legacy invalid bytes."""
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
PROGRESS = PROJECT / "review" / "tracker_all13" / "tracking_progress.md"
data = PROGRESS.read_bytes()
old_queue = (
    b"- The next containment scan found 40 unreviewed candidate tracklets; V225 rendered 28 across NEU001/002/003 and HUCE002. "
    b"Twelve candidates remain outside that batch and will stay in the next queue. [V225 batch](gap_redetection_review/short_track_containment_review_v225_batch1/)."
)
new_queue = (
    b"- The next containment scan found 40 candidates; V225 reviewed 28, and the 12 remaining candidates were all rendered and reviewed in V226. "
    b"V226 removed 12 exact rows from 8 confirmed duplicate sub-box tracks and held 4 ambiguous tracks. A V226 rescan found zero remaining contained 1-5-box candidates. "
    b"[V225 outcomes](gap_redetection_review/short_track_containment_review_v225_batch1/review_outcomes.json); "
    b"[V226 outcomes](gap_redetection_review/short_track_containment_review_v226_batch1/review_outcomes.json); "
    b"[V226 integrity](botsort_by_class_60_repaired_v226/integrity_audit.json)."
)
if data.count(old_queue) != 1:
    raise SystemExit(f"Expected one stale V225 queue paragraph, found {data.count(old_queue)}")
data = data.replace(old_queue, new_queue, 1)
old_total = b"- Confirmed row removals across V216-V224 total 321. Outputs remain cleaned pseudo-labels, not ground truth."
new_total = b"- Confirmed row removals across V216-V227 total 369. Outputs remain cleaned pseudo-labels, not ground truth."
if data.count(old_total) != 1:
    raise SystemExit(f"Expected one cumulative total line, found {data.count(old_total)}")
data = data.replace(old_total, new_total, 1)
heading = b"## V225/V226 containment complete; V227 broad short-track review"
if heading in data:
    raise SystemExit("V227 progress section already exists; refusing to append twice")
section = """

## V225/V226 containment complete; V227 broad short-track review
- V225 reviewed 28 containment candidates; 16 duplicate sub-box tracks lost 35 exact rows, while 12 candidates remained HOLD. V226 reviewed all 12 candidates left by the scan; 8 duplicate sub-box tracks lost 12 exact rows and 4 remained HOLD. All integrity checks passed. The final containment rescan found zero unreviewed nested 1-5-box candidates.
- Full V226 audit counted 8,989 short tracks / 24,236 boxes, with zero high-IoU duplicate candidates and zero invalid boxes. V227 ranked 7,320 not-yet-reviewed tracks for inspection and rendered 50 across 13 videos (10 cars, 20 motorcycles, 20 people). Three reviewers and root cross-check confirmed only hust_003 person ID28086 at f944 as a static-background hit; one row was removed and 49 candidates stayed HOLD. V227 integrity passed: 2,162,224 -> 2,162,223 detections. [Audit](gap_redetection_review/short_track_audit_v226.json); [V227 outcomes](gap_redetection_review/short_track_noise_review_v227_batch1/review_outcomes.json); [V227 integrity](botsort_by_class_60_repaired_v227/integrity_audit.json).
- The V225 long-gap report contains 16,613 same-ID gaps and 23,300 different-ID reacquisition candidates (9,978 involving a 1-5-box tracklet). Full-lifetime review rejects local bridges for neu_002 motorcycle IDs 20017/20695 and ptit_001 person IDs 25104/24930 because both IDs coexist on separate objects elsewhere. hust_003 motorcycle IDs 5155/19 remain HOLD. Two person bridges (neu_001 IDs 1878/2034; vutm_001 IDs 89532/72930) remain plausible, but are not merged pending fresh visual review on the next source version.
- No ID merge was applied in this pass. All versions remain reviewed pseudo-labels, not ground truth.
"""
with PROGRESS.open("wb") as stream:
    stream.write(data)
    stream.write(section.replace("\n", "\r\n").encode("utf-8"))
print(PROGRESS)
