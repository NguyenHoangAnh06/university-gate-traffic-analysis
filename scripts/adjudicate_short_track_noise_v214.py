"""Record conservative visual adjudication for V214's sparse-track batch."""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BATCH = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v214_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"

REMOVE = {
    9: "Across f534-f538, this car-class box occupies the same small vehicle region as continuing truck ID34; at f538 it overlaps ID34 directly, and the truck track continues before and after. The source crop shows one partially occluded vehicle. Remove only the wrong-class car rows.",
    11: "At f1281, the motorcycle box encloses the torso of a red-shirt pedestrian standing/walking beside the road. The crop shows no motorcycle inside the box; remove this singleton wrong-class row.",
    25: "At f2213, the person box encloses the seated rider on motorcycle ID19. Under the project convention, mounted riders are not separate pedestrian targets; remove the rider-as-person row.",
    31: "Across f2472-f2473, the person box follows the rider mounted on motorcycle ID82033 (overlap about 0.43-0.46 in both frames). Remove the two separate rider-as-person rows.",
    34: "At f899, the person box encloses the rider seated on motorcycle ID25951 (IoU about 0.58). Remove the rider-as-person row under the project convention.",
    40: "At f1238, this singleton person box is almost exactly duplicated by continuing person ID68460; both cover the same person, whose stable track spans f1232-f1240. Remove only the duplicate ID68766 row.",
    46: "Across f1053-f1054, the motorcycle boxes overlap continuing person ID61110 strongly (about 0.76 and 0.66 IoU). The focus crops show a pedestrian and no motorcycle inside this box; remove the two wrong-class motorcycle rows.",
    51: "Across f2099-f2105, the short car track duplicates the same edge-truncated vehicle as continuing truck ID592; at f2099 their boxes are nearly identical (IoU about 0.98), and their image-space motion matches. Remove only the wrong-class car rows.",
    58: "Across f787-f789, the car box remains fixed on the metal gate/fence while the source crops show no car in that region. Remove these three static-background false positives.",
}

PARTIAL_REMOVE = {
    3: {
        "frames": [1294, 1295],
        "evidence": "At f1294-f1295, short car ID1400 overlaps the same moving foreground car already represented by continuing car ID1388; the frame crops show one vehicle and the boxes move together. At f1296 ID1388 is absent and ID1400 is the only box on the visible car, so preserve f1296 and remove only the two duplicate rows.",
    }
}

HOLD_EVIDENCE = (
    "Reviewed the contact page, selected focus crops, neighboring frames, and same-frame overlaps. "
    "Available evidence does not resolve this candidate as a false detection, wrong class, rider duplicate, "
    "or duplicate of a stable track. Preserve pending clearer review; short track length/confidence alone is not deletion evidence."
)


def main():
    if OUTCOMES.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTCOMES}")
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if len(candidates) != 60 or set(REMOVE) & set(PARTIAL_REMOVE):
        raise AssertionError("Expected 60 candidates and disjoint decisions")
    reviewed = []
    counts = Counter()
    removed_rows = 0
    for index, candidate in enumerate(candidates, 1):
        frames = [int(frame) for frame in candidate["frames"]]
        if index in REMOVE:
            verdict, evidence, remove_frames = "REMOVE_TRACKED", REMOVE[index], frames
        elif index in PARTIAL_REMOVE:
            verdict = "PARTIAL_REMOVE_TRACKED"
            evidence = PARTIAL_REMOVE[index]["evidence"]
            remove_frames = PARTIAL_REMOVE[index]["frames"]
            if not set(remove_frames).issubset(frames):
                raise AssertionError(f"Partial removal outside candidate #{index}")
        else:
            verdict, evidence, remove_frames = "HOLD", HOLD_EVIDENCE, []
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
    if removed_rows != 21:
        raise AssertionError(f"Expected 21 exact row removals, got {removed_rows}")
    result = {
        "review_batch": "short_track_noise_review_v214_batch1",
        "selection_source_version": 213,
        "adjudication_source_version": 213,
        "target_label_version": 214,
        "reviewed_tracklet_count": 60,
        "root_verdict_counts": dict(counts),
        "review_method": (
            "Root visually reviewed all five contact pages, inspected selected focus sheets, and computed same-frame overlaps "
            "against tracked/untracked hypotheses with neighboring context. This pass prioritizes 1-5-box tracklets. "
            "Track length or confidence alone was never a deletion rule. Edge-truncated and otherwise ambiguous objects remain HOLD. "
            "Mounted riders are not separate pedestrians; bicycles remain out of scope. Exact-row repairs are pseudo-label cleanup, not ground truth."
        ),
        "expected_removed_tracked_rows": removed_rows,
        "reviewed_outcomes": reviewed,
    }
    OUTCOMES.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "outcomes": 60, "verdicts": dict(counts), "removed_rows": removed_rows, "path": str(OUTCOMES)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
