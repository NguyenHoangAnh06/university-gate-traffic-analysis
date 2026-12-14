"""Derive the V154 short-track audit from V153 after one exact track removal."""

import copy
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13" / "gap_redetection_review"
SOURCE = ROOT / "short_track_audit_v153.json"
OUT = ROOT / "short_track_audit_v154.json"


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    audit = copy.deepcopy(json.loads(SOURCE.read_text(encoding="utf-8")))
    if audit.get("version") != 153:
        raise AssertionError("Expected V153 audit")
    video = audit["videos"]["huce_003"]
    matched = [track for track in video["short_tracks"] if int(track["track_id"]) == 64]
    if len(matched) != 1 or matched[0]["class"] != "truck" or len(matched[0]["detections"]) != 2:
        raise AssertionError("Expected the exact two-box HUCE003 truck track 64")
    video["short_tracks"] = [track for track in video["short_tracks"] if int(track["track_id"]) != 64]

    for entry in audit["videos"].values():
        tracks = entry["short_tracks"]
        class_tracks = Counter(track["class"] for track in tracks)
        class_boxes = Counter(detection["class"] for track in tracks for detection in track["detections"])
        length_counts = Counter(str(len(track["detections"])) for track in tracks)
        entry["short_track_count"] = len(tracks)
        entry["short_box_count"] = sum(len(track["detections"]) for track in tracks)
        entry["track_counts_by_class"] = dict(class_tracks)
        entry["box_counts_by_class"] = dict(class_boxes)
        entry["track_counts_by_length"] = dict(length_counts)
    audit["version"] = 154
    audit["source"] = "botsort_by_class_60_repaired_v154"
    audit["derived_from"] = (
        "short_track_audit_v153.json minus exactly huce_003 truck ID64 (frames 1229-1230); "
        "deleting detections cannot introduce duplicate or invalid boxes"
    )
    OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    total_tracks = sum(v["short_track_count"] for v in audit["videos"].values())
    total_boxes = sum(v["short_box_count"] for v in audit["videos"].values())
    print(json.dumps({"audit": str(OUT), "short_tracks": total_tracks, "short_boxes": total_boxes}, indent=2))


if __name__ == "__main__":
    main()
