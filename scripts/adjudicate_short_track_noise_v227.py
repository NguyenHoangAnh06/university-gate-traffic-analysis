"""Record conservative, cross-checked visual decisions for V227 sparse tracks."""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BATCH = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v227_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"

REMOVE = {
    28: (28086, [944], "The person box [1094,393.5,1106,424] lies on static foliage/facade structure. Neighboring source frames f942-f946 show no person at that location; visible people are elsewhere. Remove only the single background false-positive row."),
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
    if (counts["REMOVE_TRACKED"], counts["PARTIAL_REMOVE_TRACKED"], counts["HOLD"], removed_rows) != (1, 0, 49, 1):
        raise AssertionError(f"Unexpected adjudication totals: {dict(counts)}, removed rows={removed_rows}")
    result = {
        "review_batch": "short_track_noise_review_v227_batch1",
        "selection_source_version": 226,
        "adjudication_source_version": 226,
        "target_label_version": 227,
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
