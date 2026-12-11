"""Build exact V146 bus/truck duplicate-class corrections reviewed from source video."""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
LABELS = ROOT / "botsort_by_class_60_repaired_v146"
OUT = ROOT / "gap_redetection_review" / "class_confusion_decision_v147.json"


def main():
    # A truck-class fragment of a visually confirmed bus. If the canonical bus
    # track is already present in that frame, suppress the duplicate truck box;
    # otherwise correct class and ID so the bus track stays continuous.
    merge_specs = [
        ("VUTM001 bus57 / truck736", "vutm_001", 736, 57,
         "Source frames across the full fragment show the same white passenger bus moving continuously; bus ID57 is the long track."),
        ("HUST003 bus177 / truck364", "hust_003", 364, 177,
         "Source timeline shows the same gray passenger bus moving left; bus ID177 is the existing canonical track."),
        ("NEU001 bus69 / truck268", "neu_001", 268, 69,
         "Source frames show the same green city bus; truck ID268 is a short duplicate/class-confusion fragment."),
        ("NEU001 bus141 / truck718", "neu_001", 718, 141,
         "Source timeline shows the same illuminated green bus front; truck ID718 is a partial duplicate/class-confusion fragment."),
    ]
    class_only_spec = (
        "HUST002 truck250 as bus", "hust_002", 250,
        "Source timeline shows one white passenger minibus moving across the frame; truck ID250 is the longer track and has a short duplicate bus ID99.",
    )
    cache = {}

    def frame(video, index):
        if video not in cache:
            cache[video] = (LABELS / f"{video}.jsonl").read_text(encoding="utf-8").splitlines()
        return json.loads(cache[video][index])

    track_counts = Counter()
    class_remaps = []
    suppressions = []

    for case, video, truck_id, bus_id, rationale in merge_specs:
        video_rows = []
        for index, line in enumerate(cache.setdefault(video, (LABELS / f"{video}.jsonl").read_text(encoding="utf-8").splitlines())):
            record = json.loads(line)
            trucks = [d for d in record["detections"]
                      if d.get("track_id") == truck_id and d.get("class") == "truck"]
            buses = [d for d in record["detections"]
                     if d.get("track_id") == bus_id and d.get("class") == "bus"]
            if not trucks:
                continue
            if len(trucks) != 1 or len(buses) > 1:
                raise AssertionError(f"Ambiguous track rows at {video}:{index}")
            track_counts[(video, truck_id)] += 1
            truck = trucks[0]
            if buses:
                suppressions.append({
                    "review_case": case,
                    "video": video,
                    "frame": index,
                    "class": "truck",
                    "track_id": truck_id,
                    "exact_xyxy": truck["xyxy"],
                    "review_basis": rationale + " Keep the same-frame bus box.",
                })
            else:
                class_remaps.append({
                    "review_case": case,
                    "video": video,
                    "frame": index,
                    "from_class": "truck",
                    "to_class": "bus",
                    "from_id": truck_id,
                    "to_id": bus_id,
                    "exact_xyxy": truck["xyxy"],
                    "track_repair": "reviewed_bus_truck_class_merge",
                    "review_basis": rationale,
                })

    # Same bus 250 is a longer truck-class track; correct it in place. Bus 99
    # overlaps the same vehicle in five frames and is the duplicate fragment.
    case, video, truck_id, rationale = class_only_spec
    for index, line in enumerate(cache.setdefault(video, (LABELS / f"{video}.jsonl").read_text(encoding="utf-8").splitlines())):
        record = json.loads(line)
        trucks = [d for d in record["detections"]
                  if d.get("track_id") == truck_id and d.get("class") == "truck"]
        buses = [d for d in record["detections"]
                 if d.get("track_id") == 99 and d.get("class") == "bus"]
        if trucks:
            if len(trucks) != 1 or len(buses) > 1:
                raise AssertionError(f"Ambiguous HUST002 truck250/bus99 at {index}")
            track_counts[(video, truck_id)] += 1
            row = trucks[0]
            class_remaps.append({
                "review_case": case,
                "video": video,
                "frame": index,
                "from_class": "truck",
                "to_class": "bus",
                "from_id": truck_id,
                "to_id": truck_id,
                "exact_xyxy": row["xyxy"],
                "track_repair": "reviewed_bus_truck_class_merge",
                "review_basis": rationale,
            })
            if buses:
                suppressions.append({
                    "review_case": case,
                    "video": video,
                    "frame": index,
                    "class": "bus",
                    "track_id": 99,
                    "exact_xyxy": buses[0]["xyxy"],
                    "review_basis": rationale + " Keep the better-supported longer ID250 detection.",
                })

    expected_counts = {
        ("vutm_001", 736): 36,
        ("hust_003", 364): 16,
        ("neu_001", 268): 16,
        ("neu_001", 718): 21,
        ("hust_002", 250): 15,
    }
    if dict(track_counts) != expected_counts:
        raise AssertionError(f"Reviewed truck tracks differ from expected full lifetimes: {dict(track_counts)}")
    if len(class_remaps) != 50:
        raise AssertionError(f"Expected 50 class/ID corrections, found {len(class_remaps)}")
    if len(suppressions) != 59:
        raise AssertionError(f"Expected 59 duplicate suppressions, found {len(suppressions)}")

    decision = {
        "source_version": 146,
        "target_version": 147,
        "review_summary": "Correct visually confirmed bus detections mislabeled as truck across four videos, merge short duplicate IDs into existing bus tracks, and correct one longer minibus truck-class track. The HUST002 bus123/truck340 pair remains on hold because its minibus taxonomy is ambiguous.",
        "reviewed_class_remaps": class_remaps,
        "reviewed_suppressions": suppressions,
        "expected_class_and_id_corrections": len(class_remaps),
        "expected_removed_rows": len(suppressions),
        "expected_output_box_count": 2164407 - len(suppressions),
        "review_notes": {
            "full_source_track_counts": {f"{video}:{track}": count for (video, track), count in track_counts.items()},
            "correction_cases": [spec[0] for spec in merge_specs] + [class_only_spec[0]],
            "held_case": "HUST002 bus123/truck340: same vehicle likely, but passenger minibus may map to car under the project taxonomy.",
        },
    }
    OUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "decision": str(OUT),
        "class_and_id_corrections": len(class_remaps),
        "suppressed_duplicates": len(suppressions),
        "expected_output_boxes": decision["expected_output_box_count"],
        "track_counts": {f"{video}:{track}": count for (video, track), count in track_counts.items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
