"""Record root visual adjudication for V210's 60 sparse-track candidates."""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BATCH = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v210_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"


DECISIONS = {
    1: ("HOLD", "The small bicycle-class box overlaps a person and a two-wheeler in dense traffic; the visible crop does not resolve whether this is a bicycle, motorcycle, or rider box. Preserve pending a clearer view."),
    2: ("REMOVE_TRACKED", "Across all five candidate frames this bicycle row is the same physical moving two-wheeler as the continuing motorcycle ID60571 (IoU about 0.96–0.99). Remove the wrong-class duplicate; preserve the longer motorcycle track."),
    3: ("REMOVE_TRACKED", "The candidate bicycle row is a duplicate class hypothesis for the continuing motorcycle ID23107; at frame 752 their boxes match (IoU about 0.99), with the same rider/vehicle continuing through adjacent frames. Remove only the bicycle rows."),
    4: ("KEEP", "The one-frame car hypothesis is a plausible visible vehicle fragment at night; the crop does not establish a false positive. Preserve."),
    5: ("HOLD", "The red vehicle is visible, but its car-versus-truck label conflicts with large untracked truck proposals in two frames. Preserve until class scope can be reviewed."),
    6: ("REMOVE_TRACKED", "In both frames the car-class box covers a rider/motorcycle at the right edge, not a separate car. The nearby long car track ID1652 is a different vehicle to the left. Remove the two false car rows."),
    7: ("REMOVE_TRACKED", "The singleton car box falls on the dark tree trunk beside the separate car ID4232; no car is visible inside the candidate box. Remove this background false positive."),
    8: ("HOLD", "A small vehicle-like region is present, but this singleton overlaps an untracked car proposal and the night/occlusion makes duplicate identity uncertain. Preserve."),
    9: ("HOLD", "The tiny night-scene car hypothesis is too small and glare-obscured to distinguish a real car fragment from a spurious box. Preserve."),
    10: ("KEEP", "The candidate follows a visible road vehicle over four frames with a consistent car box; no definite duplicate was found."),
    11: ("KEEP", "The small but stable edge-of-frame boxes align with a real partial car. Preserve the two observations."),
    12: ("HOLD", "The four boxes cover only a few pixels on a distant object; the scene does not support a reliable car-versus-noise decision. Preserve."),
    13: ("HOLD", "The short car track lies in a highly occluded/fixed-background region; available frames do not settle whether it is a vehicle or a structure fragment. Preserve."),
    14: ("HOLD", "The motorcycle is plausible, but one frame overlaps an untracked motorcycle proposal; the sparse view does not establish whether that proposal is the same vehicle. Preserve."),
    15: ("KEEP", "A moving motorcycle is visible in both boxes; the person overlap is consistent with its rider rather than evidence that the vehicle box is false."),
    16: ("KEEP", "A motorcycle is visible over both frames; nearby person/untracked boxes are consistent with riders and do not establish a duplicate vehicle."),
    17: ("HOLD", "The two small night boxes near another vehicle are ambiguous under glare; preserve pending a clearer distinction from background/light artifacts."),
    18: ("HOLD", "The motorcycle-like object is plausible, but one frame overlaps an untracked motorcycle proposal and two frames are insufficient to prove duplication. Preserve."),
    19: ("HOLD", "The singleton motorcycle box overlaps both a person and another motorcycle in dense traffic; the crop cannot identify which physical object it covers. Preserve."),
    20: ("HOLD", "The short motorcycle hypothesis is entangled with a rider/person box and a separate short motorcycle track; identity is unresolved. Preserve."),
    21: ("KEEP", "The two-frame motorcycle box lies on a visible two-wheeler in the traffic cluster; rider overlap is expected and no exact duplicate is established."),
    22: ("HOLD", "The motorcycle is plausible, but one frame also has an untracked motorcycle hypothesis in the same crowded region. Preserve until same-object identity is clearer."),
    23: ("KEEP", "A small moving motorcycle is visible in both consecutive boxes on the open roadway; no contradictory duplicate was found."),
    24: ("HOLD", "The singleton person box is very small and overlaps a weak motorcycle proposal; pedestrian-versus-rider identity is unresolved. Preserve."),
    25: ("HOLD", "The singleton person box overlaps a motorcycle in traffic; the crop does not determine whether it is a separate pedestrian or rider. Preserve."),
    26: ("HOLD", "The singleton person box overlaps a motorcycle, with insufficient visible detail to distinguish rider from nearby pedestrian. Preserve."),
    27: ("KEEP", "The red-shirt pedestrian is visibly standing at the roadside in both frames; a passing motorcycle overlap does not make the person box a duplicate."),
    28: ("KEEP", "A person is visibly present in the candidate crop and the singleton is not contradicted by another same-object person track."),
    29: ("HOLD", "A person-sized object is visible in traffic, but the singleton could be a pedestrian or a rider. Preserve because the class/object identity is not certain."),
    30: ("HOLD", "A real person is visible at night, but same-frame untracked person hypotheses overlap; the sparse frames do not resolve which box is best. Preserve."),
    31: ("HOLD", "The narrow singleton lies near a tree/building edge and may be a partially occluded person; visual evidence is insufficient for deletion."),
    32: ("KEEP", "A person is visible near the motorcycle; the box represents a human instance, not the vehicle itself. Preserve."),
    33: ("KEEP", "A person is visible across the three-frame sequence; motorcycle overlap is consistent with a person beside/on a vehicle and does not prove a false person box."),
    34: ("REMOVE_TRACKED", "At f847 the person box aligns with and strongly overlaps motorcycle ID24763; the crop shows the person mounted on the motorcycle. The project rule excludes mounted riders as separate pedestrian targets. Remove only the person row."),
    35: ("REMOVE_TRACKED", "At f1483 the singleton person box is directly over the visible rider of motorcycle ID47899; their x-range aligns and the person is mounted. Apply the project rule that mounted riders are not separate pedestrian targets."),
    36: ("REMOVE_TRACKED", "At f70 the crop clearly shows a person seated on the parked motorcycle inside the person box. Under the project rule, remove this mounted-rider person row while preserving the motorcycle."),
    37: ("HOLD", "The person appears in a crowded area with a nearby motorcycle hypothesis; preserve because the sparse crop cannot settle the overlap."),
    38: ("KEEP", "A person is visibly standing near the gate. No same-object duplicate is established."),
    39: ("REMOVE_TRACKED", "Across f1710–1712 the person box follows motorcycle ID66301 at nearly identical coordinates (IoU rises to about 0.94); the crop shows the rider mounted on that moving motorcycle. Remove the rider-as-person rows per project policy."),
    40: ("KEEP", "A person is visible in the singleton box; the modest overlap with another person box does not establish a duplicate."),
    41: ("REMOVE_TRACKED", "At f1797 the person box aligns over the visible rider of continuing motorcycle ID71119; the person is mounted on the vehicle. Remove the person row under the project rider rule."),
    42: ("HOLD", "Two person boxes overlap in one frame and the crop does not distinguish duplicate detections from nearby people. Preserve."),
    43: ("HOLD", "A small person-like object is visible near a sign/vehicle; one frame is insufficient to rule out a partial or duplicate detection. Preserve."),
    44: ("KEEP", "A real parked scooter is visible among the tightly packed motorcycles. The overlap with a nearby long track is not enough to identify it as the same scooter."),
    45: ("KEEP", "The two-frame boxes follow a visible motorcycle/rider; the person overlap is expected and does not imply a false vehicle."),
    46: ("KEEP", "The two-frame motorcycle hypothesis covers a visible two-wheeler with a rider. The high person overlap reflects the rider, not a duplicate motorcycle box."),
    47: ("HOLD", "This singleton overlaps a long motorcycle track and a person; with neighboring vehicles crowded together, same-object identity remains uncertain."),
    48: ("KEEP", "A real moving motorcycle is visible in both frames; overlap with the rider/person is expected."),
    49: ("KEEP", "A plausible motorcycle is visible in the singleton frame; no definite duplicate or background false positive is established."),
    50: ("HOLD", "The short tracked motorcycle overlaps an untracked motorcycle proposal in both frames, but box overlap alone does not prove same-object identity. Preserve."),
    51: ("HOLD", "The singleton motorcycle overlaps a person strongly; a rider is plausible, but the visible fragment is too ambiguous to adjudicate safely."),
    52: ("KEEP", "A plausible road motorcycle is visible in the candidate frame. Preserve absent contradictory evidence."),
    53: ("HOLD", "The first three frames contain a low-confidence motorcycle hypothesis at the edge of a busy scene; preserve because it may be a real entering vehicle."),
    54: ("KEEP", "A distant car is visible under the overpass consistently across three frames; preserve."),
    55: ("KEEP", "The singleton box aligns with a plausible partial car at the frame edge; no definite false positive is established."),
    56: ("HOLD", "The three-frame car hypothesis is near a person and a red foreground object; available context does not distinguish a real car from a class error."),
    57: ("HOLD", "The very small edge-region car boxes are partly occluded by a canopy/sign; preserve because the object cannot be identified reliably."),
    58: ("KEEP", "A real car is visible behind the gate in the source frame. Preserve the proposal."),
    59: ("HOLD", "A real car is partly visible behind the tree, but the candidate box also covers a large tree-trunk area and may be badly localized. Preserve rather than delete the vehicle; flag its geometry for review."),
    60: ("KEEP", "A red car is visibly present behind the fence in the singleton frame; an untracked overlapping proposal does not make this tracked row a false positive."),
}


def main():
    if OUTCOMES.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTCOMES}")
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if len(candidates) != 60 or set(DECISIONS) != set(range(1, 61)):
        raise AssertionError("Expected exactly 60 candidates and 60 explicit adjudications")
    reviewed = []
    counts = Counter()
    for index, candidate in enumerate(candidates, 1):
        verdict, evidence = DECISIONS[index]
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
        "review_batch": "short_track_noise_review_v210_batch1",
        "selection_source_version": 209,
        "adjudication_source_version": 209,
        "target_label_version": 210,
        "reviewed_tracklet_count": len(reviewed),
        "root_verdict_counts": dict(counts),
        "review_method": (
            "Root visually reviewed all 60 sparse-track focus sheets, source context, neighboring frames, "
            "and available same-frame overlaps. Track length 1-5 alone was never used as a deletion rule; "
            "mounted riders are not separate pedestrian targets under the project convention. "
            "Only exact, high-confidence false rows were proposed for removal; ambiguous occlusions and "
            "possible riders/vehicles remain preserved for human review. These are pseudo-label repairs, not ground truth."
        ),
        "reviewed_outcomes": reviewed,
    }
    OUTCOMES.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "outcomes": len(reviewed), "verdicts": dict(counts), "path": str(OUTCOMES)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
