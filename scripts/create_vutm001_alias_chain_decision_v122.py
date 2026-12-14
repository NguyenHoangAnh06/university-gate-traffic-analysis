"""Build an exact, reviewed ID-bridge decision for the VUTM_001 parked bike."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v121" / "vutm_001.jsonl"
OUTPUT = GAP / "vutm001_alias_chain_decision_v122.json"
CANONICAL = 80359
SMALL_BRIDGE = 78349
BRIDGE_START_FRAME = 2591
ALIAS_RANGES = {
    84157: (2729, 2886),
    88261: (2889, 2917),
    88993: (2924, 2980),
    90487: (2986, 3004),
}
CHAIN_IDS = {CANONICAL, *ALIAS_RANGES}


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    frames = []
    with SOURCE.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            record = json.loads(line)
            if int(record.get("canonical_frame_index", -1)) != index:
                raise AssertionError(f"Noncanonical frame {index}")
            frames.append(record)

    occurrences = {track_id: [] for track_id in CHAIN_IDS | {SMALL_BRIDGE}}
    class_by_id = {}
    alias_rows = {track_id: [] for track_id in ALIAS_RANGES}
    small_remap_frames, small_suppress_frames = [], []
    rider_link_remaps = []
    for frame_index, record in enumerate(frames):
        rows = record["detections"]
        by_id = {}
        for row_index, row in enumerate(rows):
            track_id = row.get("track_id")
            if track_id is None:
                continue
            if track_id in by_id:
                raise AssertionError(f"Repeated track ID before repair at frame {frame_index}: {track_id}")
            by_id[track_id] = (row_index, row)
            if track_id in occurrences:
                occurrences[track_id].append(frame_index)
                prior_class = class_by_id.setdefault(track_id, row["class"])
                if row["class"] != prior_class:
                    raise AssertionError(f"Track ID {track_id} changes class")

        chain_present = CHAIN_IDS.intersection(by_id)
        if len(chain_present) > 1:
            raise AssertionError(f"Alias chain IDs co-occur before merge at frame {frame_index}: {sorted(chain_present)}")
        if SMALL_BRIDGE in by_id and frame_index >= BRIDGE_START_FRAME:
            small_row = by_id[SMALL_BRIDGE][1]
            if small_row["class"] != "motorcycle":
                raise AssertionError(f"Bridge ID changed class at frame {frame_index}")
            if chain_present:
                small_suppress_frames.append(frame_index)
            else:
                small_remap_frames.append(frame_index)

        for row_index, row in enumerate(rows):
            for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                old_id = row.get(field)
                remap_allowed = old_id in ALIAS_RANGES or (
                    old_id == SMALL_BRIDGE and frame_index >= BRIDGE_START_FRAME
                )
                if remap_allowed:
                    rider_link_remaps.append({
                        "frame": frame_index, "row_index": row_index, "track_id": row.get("track_id"),
                        "field": field, "from_track_id": old_id, "to_track_id": CANONICAL,
                    })

    for alias_id, (start, end) in ALIAS_RANGES.items():
        observed = occurrences[alias_id]
        if not observed or min(observed) < start or max(observed) > end:
            raise AssertionError(f"Unexpected lifetime for alias {alias_id}: {min(observed)}..{max(observed)}")
    if occurrences[CANONICAL] == [] or occurrences[SMALL_BRIDGE] == []:
        raise AssertionError("Canonical or small bridge track is missing")
    if class_by_id.get(CANONICAL) != "motorcycle":
        raise AssertionError("Canonical track is not a motorcycle")

    decision = {
        "source_version": 121,
        "target_version": 122,
        "video": "vutm_001",
        "class": "motorcycle",
        "canonical_track_id": CANONICAL,
        "evidence": [
            "gap_redetection_review/vutm001_large_id_chain_v120/track_id_chain.jpg",
            "gap_redetection_review/nested_same_class_followup_v120/page_01.jpg",
            "gap_redetection_review/nested_same_class_followup_v120/page_02.jpg",
            "gap_redetection_review/nested_same_class_followup_v120/page_03.jpg",
        ],
        "review_summary": "Independent visual and lifetime reviews identify one parked motorcycle. Large track fragments do not co-occur; their endpoint boxes remain spatially continuous. ID 78349 is a smaller partial box on that same motorcycle.",
        "alias_tracks": [
            {"from_track_id": track_id, "to_track_id": CANONICAL,
             "observed_frames": occurrences[track_id],
             "reviewed_lifetime_range": list(frame_range),
             "observations": len(occurrences[track_id]),
             "review_status": "high_confidence_same_object"}
            for track_id, frame_range in ALIAS_RANGES.items()
        ],
        "small_bridge_track_id": SMALL_BRIDGE,
        "small_bridge_start_frame": BRIDGE_START_FRAME,
        "small_bridge_remap_frames": small_remap_frames,
        "small_bridge_suppress_frames": small_suppress_frames,
        "small_bridge_policy": "Before frame 2591 preserve ID 78349 because the preceding ID 66493 has a possible target switch. From frame 2591 onward, map its solo observations to canonical ID 80359; on co-present frames remove only the partial 78349 box and retain the larger chain box.",
        "rider_link_remaps": rider_link_remaps,
        "expected_alias_observations_remapped": sum(len(occurrences[track_id]) for track_id in ALIAS_RANGES),
        "expected_small_bridge_observations_remapped": len(small_remap_frames),
        "expected_small_partial_rows_removed": len(small_suppress_frames),
        "expected_changed_frames": len(set().union(
            *(set(occurrences[track_id]) for track_id in ALIAS_RANGES),
            set(small_remap_frames), set(small_suppress_frames))),
    }
    OUTPUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "decision_file": str(OUTPUT),
        "alias_observations_to_remap": decision["expected_alias_observations_remapped"],
        "small_bridge_observations_to_remap": len(small_remap_frames),
        "small_partial_rows_to_remove": len(small_suppress_frames),
        "changed_frames": decision["expected_changed_frames"],
        "rider_link_remaps": len(rider_link_remaps),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
