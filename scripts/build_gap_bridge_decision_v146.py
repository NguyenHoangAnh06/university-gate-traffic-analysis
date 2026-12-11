"""Build the exact, reviewed V145 -> V146 box/ID repair decision."""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
LABELS = ROOT / "botsort_by_class_60_repaired_v145"
OUT = ROOT / "gap_redetection_review" / "gap_bridge_decision_v146.json"


def main():
    cache = {}

    def frame(video, index):
        if video not in cache:
            cache[video] = (LABELS / f"{video}.jsonl").read_text(encoding="utf-8").splitlines()
        return json.loads(cache[video][index])

    bridges = []
    bridge_specs = [
        ("R21-C1", "vutm_002", "motorcycle", 31333, 19369,
         list(range(992, 1019)) + list(range(1023, 1046))),
        ("R21-C5", "vutm_001", "person", 33888, 29700,
         [655] + list(range(674, 684))),
        ("R21-C20", "hust_002", "car", 1478, 1586,
         [296, 297, 298, 299, 300, 302, 313, 314, 315, 316, 317, 318, 319,
          322, 323, 324, 325, 338, 339, 340, 341, 342, 354, 355, 356, 357]),
    ]

    suppressions = []

    def suppress(case, video, cls, track_id, frames, rationale):
        for index in frames:
            matches = [d for d in frame(video, index)["detections"]
                       if d.get("track_id") == track_id and d.get("class") == cls]
            if len(matches) != 1:
                raise AssertionError(f"{case}: expected one exact source at {video}:{index}, found {len(matches)}")
            suppressions.append({
                "review_case": case, "video": video, "frame": index,
                "class": cls, "track_id": track_id,
                "exact_xyxy": matches[0]["xyxy"], "review_basis": rationale,
            })

    # Confirmed long false tracks: static scene alias and a bicycle called a motorcycle.
    whole_tracks = [
        ("R22-static-sign-alias-HUST001", "hust_001", "car", 9,
         "Full-lifetime timeline stays on the fixed pedestrian sign/overhead structure; raw detector labels cycle bus/car/truck."),
        ("R22-static-sign-alias-HUST001", "hust_001", "car", 146,
         "Second overlapping ID on the same fixed sign/overhead structure; near-identical to ID9."),
        ("R22-static-sign-alias-HUST001", "hust_001", "truck", 100,
         "Short truck-class duplicate on the same fixed sign/overhead structure; overlaps ID9 at frames 569-580."),
        ("R22-bicycle-misclassified-motorcycle", "vutm_002", "motorcycle", 3265,
         "Same stationary pedal bicycle as out-of-scope bicycle ID269 in 1,812 frames (median IoU .976); checked at six times across the full clip."),
    ]
    whole_counts = Counter()
    whole_lookup = {(video, cls, tid): case for case, video, cls, tid, _ in whole_tracks}
    for video in sorted({video for _, video, _, _, _ in whole_tracks}):
        with (LABELS / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for index, line in enumerate(stream):
                record = json.loads(line)
                for row in record["detections"]:
                    case = whole_lookup.get((video, row.get("class"), row.get("track_id")))
                    if case:
                        rationale = next(item[4] for item in whole_tracks if item[0] == case)
                        suppressions.append({
                            "review_case": case, "video": video, "frame": index,
                            "class": row["class"], "track_id": row["track_id"],
                            "exact_xyxy": row["xyxy"], "review_basis": rationale,
                        })
                        whole_counts[case] += 1
    if any(whole_counts[item[0]] == 0 for item in whole_tracks):
        raise AssertionError(f"Reviewed whole track missing from V145: {dict(whole_counts)}")

    # Frame-exact short false positives and duplicates confirmed from source images.
    explicit = [
        ("R21-short-b3-C13-sign", "huce_003", "motorcycle", 22423, [1707, 1708], "False motorcycle boxes on a fixed roadside signboard."),
        ("R21-short-b3-C18-duplicate", "vutm_001", "bus", 87, [2960], "Exact duplicate of bus ID99; keep the longer repaired bus track."),
        ("R21-short-b3-C19-duplicate", "vutm_002", "truck", 532, [2353], "Exact duplicate of corrected truck ID2600."),
        ("R21-short-b3-C20-sign", "neu_001", "truck", 922, [1576, 1577], "Truck boxes fall on the fixed illuminated signboard above the green bus."),
        ("R22-short-b2-blue-umbrella", "neu_002", "person", 4758, [29], "False person box on a blue umbrella canopy; independently cross-reviewed twice."),
        ("R22-short-b2-motorcycle-class", "ptit_001", "bicycle", 311, [1873, 1874], "Wrong-class bicycle duplicate exactly overlays motorcycle ID15637; source shows a motor scooter."),
        ("R22-short-b2-person-as-bicycle", "hust_002", "bicycle", 1397, [1596], "Bicycle false positive on a standing pedestrian; no bicycle inside the box."),
        ("R22-short-b2-truck-as-bus", "neu_001", "truck", 808, [1460], "Exact truck duplicate of bus ID183; source clearly shows a bus."),
        ("R21-C5-nested-partial-duplicate", "vutm_001", "person", 33888, [653, 654], "Small partial duplicate of the same person; retain the fuller canonical ID29700 box."),
        ("R21-C5-nested-partial-duplicate", "vutm_001", "person", 29700, [682, 683], "Small partial duplicate; retain larger ID33888 boxes, remapped to canonical ID29700."),
        ("R21-C20-nested-duplicate", "hust_002", "car", 1586, [340, 341, 342], "Smaller nested duplicate; keep larger ID1478 boxes, remapped to canonical ID1586."),
    ]
    for item in explicit:
        suppress(*item)

    # Build frame-exact bridges and ensure any same-frame canonical observation
    # is explicitly suppressed to avoid a duplicated track ID after the remap.
    for case, video, cls, source_id, target_id, indices in bridge_specs:
        geometry = {}
        for index in indices:
            rows = frame(video, index)["detections"]
            source = [d for d in rows if d.get("track_id") == source_id and d.get("class") == cls]
            target = [d for d in rows if d.get("track_id") == target_id and d.get("class") == cls]
            if len(source) != 1:
                raise AssertionError(f"{case}: expected one source at {video}:{index}, found {len(source)}")
            if target:
                deleted = [s for s in suppressions if s["video"] == video and s["frame"] == index
                           and s["class"] == cls and s["track_id"] == target_id
                           and s["exact_xyxy"] == target[0]["xyxy"]]
                if len(target) != 1 or len(deleted) != 1:
                    raise AssertionError(f"{case}: canonical co-presence not resolved at {video}:{index}")
            geometry[str(index)] = source[0]["xyxy"]
        bridges.append({
            "review_case": case, "video": video, "class": cls,
            "from_id": source_id, "to_id": target_id,
            "frames": indices, "from_xyxy_by_frame": geometry,
            "expected_observations": len(indices),
        })

    keys = [(s["video"], s["frame"], s["class"], s["track_id"], tuple(s["exact_xyxy"]))
            for s in suppressions]
    if len(keys) != len(set(keys)):
        raise AssertionError("Duplicate exact suppression operation")
    decision = {
        "source_version": 145,
        "target_version": 146,
        "review_summary": "Round 21 ID bridges plus visually confirmed recurring static-background, duplicate-box, out-of-scope bicycle class-confusion, and isolated false-positive repairs. Every suppression is exact video/frame/class/track/xyxy.",
        "reviewed_bridges": bridges,
        "reviewed_suppressions": suppressions,
        "expected_removed_rows": len(suppressions),
        "expected_output_box_count": 2167098 - len(suppressions),
        "review_notes": {
            "whole_track_suppression_counts": dict(whole_counts),
            "bridge_observations_by_case": {b["review_case"]: len(b["frames"]) for b in bridges},
        },
    }
    OUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "decision": str(OUT),
        "bridge_observations": sum(len(b["frames"]) for b in bridges),
        "bridge_observations_by_case": decision["review_notes"]["bridge_observations_by_case"],
        "suppressions": len(suppressions),
        "whole_track_suppressions": dict(whole_counts),
        "expected_output_boxes": decision["expected_output_box_count"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
