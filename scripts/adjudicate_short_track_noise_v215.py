"""Record conservative visual adjudication for V215's sparse-track batch."""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BATCH = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v215_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"

REMOVE = {
    3: "Across f1272-f1275, this low-confidence car box is a merged duplicate spanning the same two foreground cars already covered by continuing IDs 1364 and 1322. The crops show the two established vehicles and no third car in the merged region; remove this short merged-box track.",
    5: "Across f277-f279, car ID950 is only a narrower fragment of the same moving vehicle already represented by continuing ID152 (corrected class car). The boxes move together and overlap by about 0.68-0.70; remove the duplicate short-track rows.",
    9: "Across f58-f61, the car box stays fixed over the concrete pillar and empty pavement. The source crops show no car inside this region; remove these four static-background false positives.",
    14: "At f977, the motorcycle proposal nearly exactly overlaps an untracked bicycle proposal (IoU about 0.94). The source shows the same cyclist/bicycle, which is out of scope and must not be mislabeled as a motorcycle; remove the tracked motorcycle row.",
    23: "At f996, the narrow person box lies on the fixed concrete pillar, with no person inside it in the source crop. Remove this singleton person false positive.",
    25: "At f1521, the person box encloses the rider seated on a blue motorcycle. Under the project convention, mounted riders are not separate pedestrian targets; remove the rider-as-person row.",
    28: "At f250, the person box encloses the rider seated on the red motorcycle. The crop shows no separate walking pedestrian; remove the rider-as-person row.",
    30: "Across f944-f945, this short person track is a second box on the same person as continuing person ID34392; their boxes overlap strongly and cover one figure in both frames. Remove only the duplicate short-track rows.",
    31: "Across f555-f556, the person box remains fixed on a narrow background structure/light, not a moving person. The focus crops show no person inside the box; remove these static-background rows.",
    33: "Across f0-f2, the person box follows the red-shirt rider seated on the motorcycle. Under the project convention, mounted riders are not separate pedestrian targets; remove these two rider-as-person rows.",
    50: "At f540, the motorcycle box encloses the torso of a red-shirt pedestrian standing beside the parked motorcycles; no motorcycle is inside the box. Remove this singleton wrong-class row.",
    55: "Across f508-f510, the car box stays on the fixed gate/metal railing and white structure; the crops show no car in that region. Remove these three static-background false positives.",
    58: "Across f1881-f1889, short car ID5390 overlaps the same small moving car already represented by continuing car ID5360 (about 0.37-0.48 IoU), with matching motion in every candidate frame. Remove only the duplicate short-track rows.",
}

PARTIAL_REMOVE = {
    2: {
        "frames": [36, 37],
        "evidence": "At f36-f37, short car ID80 exactly duplicates continuing truck ID52's box on the same dark edge-truncated vehicle. At f38 and f40 the truck box is absent and the remaining car hypothesis is not decisively a duplicate, so preserve those two car rows and remove only the exact duplicate frames.",
    },
    6: {
        "frames": [552, 553],
        "evidence": "At f552-f553, car ID944 is an exact box duplicate of continuing motorcycle ID67 on the same edge-truncated vehicle. At f554-f555 the motorcycle track is absent, so preserve the remaining car hypothesis pending clearer class evidence and remove only the duplicated frames.",
    },
}

HOLD_EVIDENCE = (
    "Reviewed the contact page, selected focus crops, neighboring source frames, and same-frame overlaps. "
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
    if removed_rows != 34:
        raise AssertionError(f"Expected 34 exact row removals, got {removed_rows}")
    result = {
        "review_batch": "short_track_noise_review_v215_batch1",
        "selection_source_version": 214,
        "adjudication_source_version": 214,
        "target_label_version": 215,
        "reviewed_tracklet_count": 60,
        "root_verdict_counts": dict(counts),
        "review_method": (
            "Root visually reviewed all five contact pages, inspected selected focus sheets, and computed same-frame overlaps "
            "against tracked/untracked hypotheses with neighboring context. This pass prioritizes 1-5-box tracklets. "
            "Track length or confidence alone was never a deletion rule. Ambiguous edge/occlusion cases remain HOLD. "
            "Mounted riders are not separate pedestrians; bicycles remain out of scope. Exact-row repairs are pseudo-label cleanup, not ground truth."
        ),
        "expected_removed_tracked_rows": removed_rows,
        "reviewed_outcomes": reviewed,
    }
    OUTCOMES.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "outcomes": 60, "verdicts": dict(counts), "removed_rows": removed_rows, "path": str(OUTCOMES)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
