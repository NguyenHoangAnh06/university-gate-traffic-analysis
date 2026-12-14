"""Derive V161 short-track counts after one exact reviewed false-positive removal."""

import copy
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13" / "gap_redetection_review"
SOURCE = ROOT / "short_track_audit_v159.json"
OUT = ROOT / "short_track_audit_v161.json"


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    audit = copy.deepcopy(json.loads(SOURCE.read_text(encoding="utf-8")))
    if audit.get("version") != 159:
        raise AssertionError("Expected V159 short-track audit")
    video = audit["videos"]["neu_001"]
    matches = [track for track in video["short_tracks"] if int(track["track_id"]) == 51]
    if len(matches) != 1 or matches[0]["class"] != "bus" or matches[0]["frames"] != [224, 254, 255]:
        raise AssertionError("Expected NEU001 bus ID51 at frames 224, 254, 255")
    video["short_tracks"] = [track for track in video["short_tracks"] if int(track["track_id"]) != 51]
    for entry in audit["videos"].values():
        tracks = entry["short_tracks"]
        entry["short_track_count"] = len(tracks)
        entry["short_box_count"] = sum(len(track["detections"]) for track in tracks)
        entry["track_counts_by_class"] = dict(Counter(track["class"] for track in tracks))
        entry["box_counts_by_class"] = dict(Counter(d["class"] for track in tracks for d in track["detections"]))
        entry["track_counts_by_length"] = dict(Counter(str(len(track["detections"])) for track in tracks))
    audit["version"] = 161
    audit["source"] = "botsort_by_class_60_repaired_v161"
    audit["derived_from"] = (
        "short_track_audit_v159.json minus exactly NEU001 bus ID51 (3 rows on a fixed information board); "
        "deleting detections cannot introduce duplicate or invalid boxes"
    )
    OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "audit": str(OUT),
        "short_tracks": sum(v["short_track_count"] for v in audit["videos"].values()),
        "short_boxes": sum(v["short_box_count"] for v in audit["videos"].values()),
    }, indent=2))


if __name__ == "__main__":
    main()
