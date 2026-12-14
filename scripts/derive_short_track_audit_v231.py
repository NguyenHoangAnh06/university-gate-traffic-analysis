"""Derive V231's 1-5-box inventory after removing the reviewed class false positive."""

import copy
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
GAP = PROJECT / "review" / "tracker_all13" / "gap_redetection_review"
SOURCE = GAP / "short_track_audit_v230.json"
OUT = GAP / "short_track_audit_v231.json"


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    audit = copy.deepcopy(json.loads(SOURCE.read_text(encoding="utf-8")))
    if audit.get("version") != 230 or audit.get("source") != "botsort_by_class_60_repaired_v230":
        raise AssertionError("Expected V230 short-track inventory")
    video = audit["videos"]["huce_002"]
    matches = [track for track in video["short_tracks"] if int(track["track_id"]) == 32953]
    if len(matches) != 1 or matches[0].get("class") != "motorcycle" or matches[0].get("frames") != [1774, 1775]:
        raise AssertionError("Expected HUCE002 motorcycle ID32953 at f1774-f1775")
    video["short_tracks"] = [track for track in video["short_tracks"] if int(track["track_id"]) != 32953]
    untracked = video.get("untracked_detections_by_class", {})
    if int(untracked.get("motorcycle", -1)) < 1:
        raise AssertionError(f"Unexpected untracked motorcycle count: {untracked}")
    untracked["motorcycle"] = int(untracked["motorcycle"]) - 1
    for entry in audit["videos"].values():
        tracks = entry["short_tracks"]
        entry["short_track_count"] = len(tracks)
        entry["short_box_count"] = sum(len(track["detections"]) for track in tracks)
        entry["track_counts_by_class"] = dict(Counter(track["class"] for track in tracks))
        entry["box_counts_by_class"] = dict(Counter(d["class"] for track in tracks for d in track["detections"]))
        entry["track_counts_by_length"] = dict(Counter(str(len(track["detections"])) for track in tracks))
    audit["version"] = 231
    audit["source"] = "botsort_by_class_60_repaired_v231"
    audit["derived_from"] = (
        "short_track_audit_v230.json minus HUCE002 motorcycle ID32953 f1774-f1775; "
        "one additional untracked motorcycle-on-pedestrian false positive at f1773 was subtracted from the untracked count"
    )
    OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "audit": str(OUT),
        "short_tracks": sum(v["short_track_count"] for v in audit["videos"].values()),
        "short_boxes": sum(v["short_box_count"] for v in audit["videos"].values()),
        "huce_002_untracked_motorcycle_count": untracked["motorcycle"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
