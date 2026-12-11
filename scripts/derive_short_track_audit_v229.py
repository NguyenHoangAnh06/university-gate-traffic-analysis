"""Derive V229's 1-5-box inventory from V228 after the exact reviewed removal."""

import copy
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = GAP / "short_track_audit_v228.json"
OUT = GAP / "short_track_audit_v229.json"


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    audit = copy.deepcopy(json.loads(SOURCE.read_text(encoding="utf-8")))
    if audit.get("version") != 228 or audit.get("source") != "botsort_by_class_60_repaired_v228":
        raise AssertionError("Expected the V228 short-track inventory")
    video = audit["videos"]["hust_001"]
    matches = [track for track in video["short_tracks"] if int(track["track_id"]) == 41040]
    if len(matches) != 1 or matches[0].get("class") != "person" or matches[0].get("frames") != [1081]:
        raise AssertionError("Expected only hust_001 person ID41040 at f1081")
    if matches[0].get("boxes") != [[930.5, 456.0, 940.5, 498.0]]:
        raise AssertionError("V228 tracklet box differs from the reviewed candidate")
    video["short_tracks"] = [track for track in video["short_tracks"] if int(track["track_id"]) != 41040]
    untracked = video.get("untracked_detections_by_class", {})
    if int(untracked.get("person", -1)) < 2:
        raise AssertionError(f"Unexpected untracked person count: {untracked}")
    untracked["person"] = int(untracked["person"]) - 2
    for entry in audit["videos"].values():
        tracks = entry["short_tracks"]
        entry["short_track_count"] = len(tracks)
        entry["short_box_count"] = sum(len(track["detections"]) for track in tracks)
        entry["track_counts_by_class"] = dict(Counter(track["class"] for track in tracks))
        entry["box_counts_by_class"] = dict(Counter(d["class"] for track in tracks for d in track["detections"]))
        entry["track_counts_by_length"] = dict(Counter(str(len(track["detections"])) for track in tracks))
    audit["version"] = 229
    audit["source"] = "botsort_by_class_60_repaired_v229"
    audit["derived_from"] = (
        "short_track_audit_v228.json minus hust_001 person ID41040 f1081; "
        "two reviewed untracked person false positives at f1080/f1082 were subtracted from the per-video untracked count"
    )
    OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "audit": str(OUT),
        "short_tracks": sum(v["short_track_count"] for v in audit["videos"].values()),
        "short_boxes": sum(v["short_box_count"] for v in audit["videos"].values()),
        "hust_001_untracked_person_count": untracked["person"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
