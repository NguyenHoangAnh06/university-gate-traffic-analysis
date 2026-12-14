"""Record conservative, cross-checked visual decisions for V220 sparse tracks."""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BATCH = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v220_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"

REMOVE = {
    3: (5372, [1553, 1592, 1593, 1594, 1595], "The car boxes remain on the fixed horizontal gate fascia at the same HUST001 ROI. This is the recurring gate false positive also seen in V218/V219; no vehicle enters the boxed strip. Remove these five static-background rows."),
    4: (5306, [1677, 1678, 1679, 1680, 1681], "Across the five frames, this short car ID is a partial duplicate on the same vehicle as stable car ID4838. Its box is fully contained by ID4838 in four frames and remains on the same vehicle edge in the intervening frame. Remove only the duplicate fragment rows."),
    7: (1310, [744, 745], "The tracked car box almost exactly matches the same-frame motorcycle hypothesis (IoU 0.939) at the gate. The visible object is a motorcycle. Remove the wrong-class car rows and retain the motorcycle hypothesis."),
    20: (73081, [2374], "The 20x18-pixel motorcycle box is virtually identical to the same-frame person box (IoU 0.989, 98.9% candidate coverage); the crop shows a human-sized shape and no separate motorcycle. Remove the wrong-class motorcycle singleton."),
    21: (49308, [1053], "This 15x26-pixel person sub-box lies 88.5% inside continuing person ID18270 at the same location; the crop shows the same person's backpack/upper body. Remove the duplicate partial-person singleton."),
    22: (37014, [1253], "The candidate person box is fully contained by car ID1862 and lies on the car body; no distinct pedestrian is visible in the crop. Remove this false person singleton."),
    26: (51120, [1372], "The person box overlaps motorcycle ID42979 at the rider's position; the crop shows a mounted rider, not a separate pedestrian. Remove the rider-as-person singleton under the project convention."),
    28: (19560, [689], "The small person box is fully contained in continuing person ID18258 at the same location and covers the same person's upper body/rider region. Remove this duplicate partial-person singleton."),
    29: (120, [0, 1], "Across f0-f1, the person box stays fixed on the vertical traffic-light/support pole; the neighboring person proposal also follows that same structure and no person moves through the box. Remove these static-background person rows."),
    30: (5208, [373], "The tracked 20x31-pixel person box is fully contained by a same-frame untracked person box (IoU 0.431); the focus crop shows the same pedestrian. Remove the tracked duplicate row and retain the other hypothesis."),
    32: (46194, [903], "The person box overlaps motorcycle ID26731 on the mounted rider (IoU 0.526; 56.5% candidate coverage). Remove the rider-as-person singleton under the project convention."),
    33: (19476, [355, 356], "The narrow person box remains fixed over the same vertical roadside sign/support at f355-f356; the crop shows no person and no independent movement. Remove these static-structure rows."),
    37: (16938, [1712], "The small person box is on the rider seated on motorcycle ID14527; this is not a separate pedestrian. Remove the rider-as-person singleton under the project convention."),
    48: (39127, [840], "The motorcycle box covers a pedestrian's backpack/upper body in the sidewalk crowd, with person ID54660 overlapping it; no motorcycle is visible in the box. Remove this wrong-class singleton."),
    49: (2647, [55, 56], "Both motorcycle boxes are near-duplicate sub-boxes of continuing motorcycle ID25 on the same vehicle (candidate coverage 97.6% and 100%). Remove the tracked duplicate rows and retain ID25."),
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
    if len(candidates) != 52:
        raise AssertionError(f"Expected the 52 candidates actually rendered, got {len(candidates)}")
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
            verdict = "REMOVE_TRACKED"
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
    if (counts["REMOVE_TRACKED"], counts["HOLD"], removed_rows) != (15, 37, 27):
        raise AssertionError(f"Unexpected adjudication totals: {dict(counts)}, removed rows={removed_rows}")
    result = {
        "review_batch": "short_track_noise_review_v220_batch1",
        "selection_source_version": 219,
        "adjudication_source_version": 219,
        "target_label_version": 220,
        "reviewed_tracklet_count": 52,
        "root_verdict_counts": dict(counts),
        "review_method": (
            "Root reviewed all five contact pages and focus sequences; three independent read-only reviewers checked separate index ranges. "
            "Root cross-checked proposed removals against the source context and exact same-frame overlaps. The pass prioritized 1-5-box tracks across all 13 videos. "
            "Track length/confidence alone was never a deletion rule. Ambiguous edge and occlusion cases remain HOLD; a visibly real motorcycle clipped at the frame edge was kept. "
            "Mounted riders are not separate pedestrians; bicycles remain out of scope. Exact-row repairs are pseudo-label cleanup, not ground truth."
        ),
        "expected_removed_tracked_rows": removed_rows,
        "reviewed_outcomes": reviewed,
    }
    OUTCOMES.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "outcomes": len(reviewed), "verdicts": dict(counts), "removed_rows": removed_rows, "path": str(OUTCOMES)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
