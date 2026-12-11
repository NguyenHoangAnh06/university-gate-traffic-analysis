"""Record visual adjudication for V212's 60 sparse-track candidates."""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BATCH = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v212_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"

REMOVE = {
    9: "Across f694–699, this car-class track is the same edge-truncated vehicle as continuing truck ID34 (IoU about 0.61–0.67 in all five candidate frames). The larger, coherent truck track is the correct object hypothesis; remove only the wrong-class car rows.",
    17: "At f628 the motorcycle box is on a group of walking pedestrians; the focus crop contains no motorcycle inside the box. Remove this singleton false motorcycle detection.",
    25: "At f1039 the person box and untracked motorcycle proposal share the exact same x-range and overlap strongly; the tiny distant object is a mounted rider in traffic, not a separate pedestrian. Remove the rider-as-person row.",
    32: "At f503 the person box is nested inside motorcycle ID13003 and the crop shows a seated person on the parked two-wheeler. Under project convention, mounted riders are not separate pedestrian targets; remove the person row.",
    33: "At f1998 the person box aligns over motorcycle ID65281 and the crop shows the person mounted on that moving motorcycle. Remove the separate rider-as-person row.",
    35: "Across f687–688 the person box follows a mounted rider; at f688 it is nearly identical to an untracked motorcycle box (IoU about 0.99). Remove both person rows under the project rider convention.",
    36: "Across f2280–2282 the person box follows motorcycle ID76159, overlapping it in all three frames; the crop shows the rider mounted on the vehicle. Remove only the person rows.",
    38: "At f923–924 the person is seated astride the bicycle/two-wheeler in the crop, not walking separately. Mounted riders are excluded as pedestrian targets; remove both person rows.",
    40: "At f301 the person box covers the rider of motorcycle ID9619 (IoU about 0.48); the source crop shows the person mounted. Remove the rider-as-person row.",
    41: "At f1089 the tracked motorcycle box is nearly identical to an untracked bicycle hypothesis (IoU about 0.92); the sequence depicts the same bicycle/cyclist. Bicycles are out of scope and must not be relabeled as motorcycles, so remove both tracked motorcycle rows.",
    52: "At f2820–2821 the car box nearly exactly overlaps continuing truck ID754 (IoU about 0.92–0.93); both frames show the same vehicle. Remove the short wrong-class car track.",
    53: "At f988–989 the short car boxes overlap continuing car ID3890 at the same fixed position, with the same y-range and right edge; neighboring frames show one vehicle, not two. Remove the three duplicate short-track rows.",
}

KEEP = {
    2: "A red car is clearly visible across four frames. Untracked overlaps do not establish a duplicate; preserve.",
    3: "A white foreground car is clearly visible. Nearby car boxes belong to the crowded road scene and do not prove same-object duplication; preserve.",
    4: "A plausible car/headlight region persists across four night frames. Preserve because no decisive false-positive evidence is present.",
    5: "A white car is visible behind the tree in all three frames. Preserve.",
    8: "A distant car is visible under the tree canopy over five frames. Preserve.",
    12: "A small motorcycle is visible in the road scene. The person overlap is consistent with its rider; preserve the vehicle box.",
    13: "A distant motorcycle is visible in the traffic scene. Preserve.",
    14: "A motorcycle/rider is visible in the source crop. Preserve the vehicle detection.",
    15: "A motorcycle is visible beside the pedestrians in the crop. Preserve the vehicle row.",
    16: "A small motorcycle is visible near the road edge. Preserve absent a confirmed duplicate.",
    19: "A motorcycle is visible beside the gate. Preserve the class-consistent vehicle box.",
    21: "People are visible in the crowded roadside scene; available overlap does not prove that this is a mounted rider. Preserve pending clarity.",
    24: "A pedestrian is visible at the roadside in the source crop. Preserve.",
    27: "A person-sized figure is visible near the crosswalk; overlapping motorcycle/person hypotheses do not resolve it as a rider. Preserve.",
    29: "A person is visible standing beside the building and scooters. Preserve.",
    31: "A pedestrian-sized figure is visible near the vehicle in two frames. Preserve absent decisive rider/duplicate evidence.",
    34: "A person-sized figure is visible between vehicles; one frame is insufficient to prove it is a mounted rider. Preserve.",
    42: "A motorcycle is visible in the night crop. Preserve.",
    44: "A motorcycle is visible at the road edge. Person overlap is consistent with a rider; preserve the vehicle row.",
    45: "A small motorcycle is visible in the candidate frame. Preserve.",
    46: "The three frames contain a visible motorcycle in traffic. Person overlap is expected for a rider; preserve the vehicle row.",
    47: "A motorcycle is visible in the road scene. Preserve.",
    49: "A small motorcycle is visible in traffic. Preserve.",
    51: "A plausible car fragment is visible under the overpass across three frames. Preserve.",
    54: "A small car is visible at the edge of the night scene. Preserve pending clearer evidence.",
    55: "A car is visible in the roadside traffic scene. Preserve.",
    60: "A white car is visible in the road scene over two frames. Preserve.",
}


def main():
    if OUTCOMES.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTCOMES}")
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if len(candidates) != 60 or set(REMOVE) & set(KEEP):
        raise AssertionError("Expected 60 candidates and disjoint decisions")
    if (set(REMOVE) | set(KEEP)) - set(range(1, 61)):
        raise AssertionError("Decision index outside this batch")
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
                "Reviewed the candidate contact sheet, focus crop when flagged, source context, and available same-frame overlaps. "
                "The limited frames do not resolve object/class identity or rider/duplicate status with enough confidence; "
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
        "review_batch": "short_track_noise_review_v212_batch1",
        "selection_source_version": 211,
        "adjudication_source_version": 211,
        "target_label_version": 212,
        "reviewed_tracklet_count": 60,
        "root_verdict_counts": dict(counts),
        "review_method": (
            "Root triaged all 60 candidates on the five contact pages, inspected focus sheets for risk/overlap cases, "
            "and computed same-frame overlaps against tracked and untracked hypotheses. Track length alone was never "
            "used as a deletion rule. Mounted riders are not separate pedestrian targets; bicycles remain out of scope. "
            "These exact-row repairs are pseudo-labels, not ground truth."
        ),
        "reviewed_outcomes": reviewed,
    }
    OUTCOMES.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "outcomes": 60, "verdicts": dict(counts), "path": str(OUTCOMES)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
