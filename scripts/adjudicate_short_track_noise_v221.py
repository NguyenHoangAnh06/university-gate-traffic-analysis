"""Record conservative, cross-checked visual decisions for V221 sparse tracks."""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BATCH = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v221_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"

REMOVE = {
    16: (685, [77], "The motorcycle box is fully contained in same-frame motorcycle ID97 at the same position; both hypotheses cover the same visible bike. Remove the short duplicate row and keep the continuing ID97."),
    20: (19165, [2230, 2231], "Both tracked motorcycle boxes are full-containment duplicates of same-frame motorcycle proposals on the same tiny distant vehicle. Remove the tracked duplicate rows; retain the other detection hypotheses."),
    24: (22650, [479], "At f479 the person box exactly matches a same-frame motorcycle box (IoU 1.0), indicating a rider/person class duplicate. Remove this exact row only; f478 remains because its class/identity is less clear."),
    28: (41238, [1435, 1436], "The person box stays fixed on a gate/pillar across f1435-f1436; the crop shows no person or independent movement. Remove both static-background rows."),
    30: (63258, [1118], "The candidate person box is fully contained in person ID61158 on the same visible pedestrian (IoU 0.432); it is a duplicate partial-person box. Remove the tracked duplicate row."),
    34: (109314, [1744, 1745], "The person box overlaps motorcycle ID80041 on the mounted rider in both frames; it is not a separate pedestrian. Remove these rider-as-person rows under the project convention."),
    36: (64164, [1139, 1140, 1141], "The person box co-moves with motorcycle ID40615 across all three frames (IoU 0.612-0.683; 62-78% candidate coverage); the crop shows the mounted rider. Remove all three rider-as-person rows."),
    37: (84246, [2197], "The person box is on the mounted rider and overlaps the same-frame motorcycle proposal (IoU 0.502). Remove this rider-as-person singleton."),
    38: (31770, [466], "The tracked person box is fully contained in the same-frame untracked person box (IoU 0.498); the crop shows the same pedestrian. Remove the tracked duplicate row."),
    40: (53370, [889], "The person upper-body box lies on the rider of motorcycle ID32995 (61.3% candidate coverage); no separate pedestrian is visible. Remove this rider-as-person singleton."),
    46: (75937, [1662, 1663, 1664], "All three motorcycle boxes are near-duplicate sub-boxes of continuing motorcycle ID73213 (98.2-100% candidate containment). Remove the tracked duplicate rows and retain ID73213."),
}

HOLD_EVIDENCE = (
    "Reviewed the contact page and focus sequence, neighboring source frames, and same-frame overlap context. "
    "Evidence does not establish a false detection, wrong class, mounted-rider duplicate, fixed-background hit, or duplicate track. "
    "Preserve pending clearer evidence; short duration or confidence alone is not deletion evidence."
)


def main():
    if OUTCOMES.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTCOMES}")
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if len(candidates) != 50:
        raise AssertionError(f"Expected exactly 50 rendered candidates, got {len(candidates)}")
    reviewed = []
    counts = Counter()
    removed_rows = 0
    for index, candidate in enumerate(candidates, 1):
        frames = [int(frame) for frame in candidate["frames"]]
        if index in REMOVE:
            expected_id, remove_frames, evidence = REMOVE[index]
            if int(candidate["track_id"]) != expected_id:
                raise AssertionError(f"Candidate #{index} ID changed: {candidate['track_id']} != {expected_id}")
            if not set(remove_frames).issubset(frames):
                raise AssertionError(f"Removal outside candidate #{index}: {remove_frames} not within {frames}")
            verdict = "REMOVE_TRACKED" if set(remove_frames) == set(frames) else "PARTIAL_REMOVE_TRACKED"
        else:
            evidence, remove_frames = HOLD_EVIDENCE, []
            verdict = "HOLD"
        counts[verdict] += 1
        removed_rows += len(remove_frames)
        reviewed.append({
            "review_index": index,
            "video": candidate["video"],
            "class": candidate["class"],
            "track_id": int(candidate["track_id"]),
            "candidate_frames": frames,
            "initial_verdict": "PENDING_VISUAL_REVIEW",
            "root_verdict": verdict,
            "root_remove_tracked_frames": remove_frames,
            "root_remove_untracked_rows": [],
            "root_evidence": evidence,
        })
    if (counts["REMOVE_TRACKED"], counts["PARTIAL_REMOVE_TRACKED"], counts["HOLD"], removed_rows) != (10, 1, 39, 18):
        raise AssertionError(f"Unexpected adjudication totals: {dict(counts)}, removed rows={removed_rows}")
    result = {
        "review_batch": "short_track_noise_review_v221_batch1",
        "selection_source_version": 220,
        "adjudication_source_version": 220,
        "target_label_version": 221,
        "reviewed_tracklet_count": 50,
        "root_verdict_counts": dict(counts),
        "review_method": (
            "Root reviewed all five contact pages and focus sequences; three independent read-only reviewers inspected separate ranges. "
            "Root cross-checked proposed rows against neighboring source frames and exact same-frame overlaps. This pass prioritized 1-5-box tracklets across all 13 videos. "
            "Track length/confidence alone was never a deletion rule. Ambiguous rider/vehicle, edge, and occlusion overlaps remain HOLD; a real motorcycle clipped at the top edge was retained. "
            "Mounted riders are not separate pedestrians; bicycles remain out of scope. Exact-row repairs are pseudo-label cleanup, not ground truth."
        ),
        "expected_removed_tracked_rows": removed_rows,
        "reviewed_outcomes": reviewed,
    }
    OUTCOMES.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "outcomes": len(reviewed), "verdicts": dict(counts), "removed_rows": removed_rows, "path": str(OUTCOMES)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
