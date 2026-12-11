"""Record visual adjudication for V211's 60 sparse-track candidates."""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BATCH = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v211_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"

REMOVE = {
    5: "At f864 this singleton car box is a partial duplicate of the same visible white car already covered by continuing car ID3242 (present f857–864); the boxes overlap and the longer track has the coherent trajectory. Remove only the short duplicate row.",
    6: "At f303–304 the car box stays fixed over a roof/ledge of the booth; no road vehicle is inside it. This is a static-background car false positive, so remove both rows.",
    25: "At f868 the person box is on the rider mounted on motorcycle ID25585 (IoU about 0.97). Apply project convention: a mounted rider is not a separate pedestrian target.",
    26: "At f210 the person box is on the front-facing rider of motorcycle ID7795. The crop shows a mounted rider, not a pedestrian; remove the person row under project convention.",
    30: "At f509–511 the person box remains fixed on a narrow shop sign/pole at the right edge, with no human silhouette. The detections are low-confidence background hits; remove all three rows.",
    34: "At f1402 the person box covers a rider mounted on motorcycle ID51415; the source crop shows the rider seated on the vehicle. Remove the separate rider-as-person row under project convention.",
    35: "At f1145–1146 the person and motorcycle ID12547 boxes have identical coordinates in both frames (IoU 1.0). This is the same two-wheeler duplicated as a person class; remove only the person rows.",
    54: "At f1722 the box is tightly aligned with motorcycle ID52639 (IoU about 0.99), and the crop clearly shows a motorcycle at the right edge, not a car. Remove the wrong-class car row.",
}

KEEP = {
    2: "A red/gray road car is visible across the three frames. Keep; no same-object duplicate was established.",
    3: "A large white foreground car is visible in both frames. Other car boxes overlap because the traffic is crowded, but they do not establish that this is the same vehicle; preserve.",
    4: "The night crop shows a vehicle/headlights behind roadside clutter across four frames. Preserve because the car is plausible and not contradicted.",
    11: "A motorcycle is visible in the singleton crop; preserve the vehicle hypothesis.",
    12: "A small motorcycle is visible; the person overlap is consistent with its rider and is not grounds to remove the vehicle row.",
    13: "A distant motorcycle is visible in the road scene. Preserve the vehicle detection.",
    15: "A parked/slow motorcycle is visible in the source crop. Preserve.",
    19: "A motorcycle-sized vehicle is visible by the gate in the source frame. Preserve absent a confirmed duplicate.",
    27: "A person-sized figure is visible beside the roadside advertising; preserve as a plausible pedestrian.",
    29: "A person is visible beside the scooters/building in the source frame. Preserve.",
    31: "A person is visible at the left roadside edge over two frames. Preserve.",
    32: "The two frames show a person standing near parked motorcycles; preserve the person instance.",
    38: "The small person detection persists for three frames in the underpass scene and remains plausible at that distance. Preserve.",
    41: "A motorcycle is visible in the singleton crop; preserve the vehicle row.",
    42: "The two boxes fall on visible motorcycles near the start of the clip. Preserve.",
    44: "A motorcycle is visible at the road edge. Preserve the class-correct vehicle box.",
    45: "A road motorcycle is visible in the candidate frame. Preserve.",
    46: "The two frames show a motorcycle/rider in traffic. Preserve the vehicle box; rider overlap is expected.",
    47: "The three boxes follow a visible motorcycle in the road scene. Preserve.",
    48: "A motorcycle is visible on the roadway in the source frame. Preserve.",
    49: "A distant motorcycle is visible; preserve the plausible singleton vehicle detection.",
    52: "The singleton car box aligns with a visible vehicle fragment. Preserve.",
    59: "A white vehicle is visible behind the tree in the source frame. Preserve the car hypothesis.",
    60: "A car is visible in the underpass traffic across both frames. Preserve.",
}


def main():
    if OUTCOMES.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTCOMES}")
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if len(candidates) != 60 or set(REMOVE) & set(KEEP):
        raise AssertionError("Expected 60 candidates and disjoint explicit decisions")
    if (set(REMOVE) | set(KEEP)) - set(range(1, 61)):
        raise AssertionError("Decision index outside the 60-candidate batch")
    reviewed = []
    counts = Counter()
    for index, candidate in enumerate(candidates, 1):
        if index in REMOVE:
            verdict, evidence = "REMOVE_TRACKED", REMOVE[index]
        elif index in KEEP:
            verdict, evidence = "KEEP", KEEP[index]
        else:
            verdict = "HOLD"
            evidence = (
                "Reviewed the candidate crop/contact sheet, source context, and available overlaps. "
                "The 1–5 frame sample does not resolve object/class identity or duplicate status with enough confidence; "
                "preserve pending a clearer human view. Short track length alone is not deletion evidence."
            )
        counts[verdict] += 1
        frames = [int(frame) for frame in candidate["frames"]]
        reviewed.append({
            "review_index": index,
            "video": candidate["video"],
            "class": candidate["class"],
            "track_id": int(candidate["track_id"]),
            "candidate_frames": frames,
            "initial_verdict": "PENDING_VISUAL_REVIEW",
            "root_verdict": verdict,
            "root_remove_tracked_frames": frames if verdict == "REMOVE_TRACKED" else [],
            "root_remove_untracked_rows": [],
            "root_evidence": evidence,
        })
    result = {
        "review_batch": "short_track_noise_review_v211_batch1",
        "selection_source_version": 210,
        "adjudication_source_version": 210,
        "target_label_version": 211,
        "reviewed_tracklet_count": len(reviewed),
        "root_verdict_counts": dict(counts),
        "review_method": (
            "Root triaged all 60 candidates on the five contact pages, inspected focus sheets for high-risk cases, "
            "and checked same-frame overlaps against tracked/untracked hypotheses. Track length alone was never a "
            "deletion rule. Mounted riders are not separate pedestrian targets under the project convention. "
            "These repairs remain pseudo-labels, not ground truth."
        ),
        "reviewed_outcomes": reviewed,
    }
    OUTCOMES.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "outcomes": len(reviewed), "verdicts": dict(counts), "path": str(OUTCOMES)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
