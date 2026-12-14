"""Derive V165 short-track inventory after two exact reviewed removals."""

import copy
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13" / "gap_redetection_review"
SOURCE = ROOT / "short_track_audit_v163.json"
OUT = ROOT / "short_track_audit_v165.json"


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    audit = copy.deepcopy(json.loads(SOURCE.read_text(encoding="utf-8")))
    if audit.get("version") != 163:
        raise AssertionError("Expected V163 short-track audit")
    removals = {
        "ptit_002": (3200, "car", [937]),
        "huce_003": (24828, "person", [883]),
    }
    for video_id, (track_id, cls, frames) in removals.items():
        video = audit["videos"][video_id]
        matches = [track for track in video["short_tracks"] if int(track["track_id"]) == track_id]
        if len(matches) != 1 or matches[0]["class"] != cls or matches[0]["frames"] != frames:
            raise AssertionError(f"Expected {video_id} {cls} ID{track_id} at {frames}")
        video["short_tracks"] = [track for track in video["short_tracks"] if int(track["track_id"]) != track_id]
    for entry in audit["videos"].values():
        tracks = entry["short_tracks"]
        entry["short_track_count"] = len(tracks)
        entry["short_box_count"] = sum(len(track["detections"]) for track in tracks)
        entry["track_counts_by_class"] = dict(Counter(track["class"] for track in tracks))
        entry["box_counts_by_class"] = dict(Counter(d["class"] for track in tracks for d in track["detections"]))
        entry["track_counts_by_length"] = dict(Counter(str(len(track["detections"])) for track in tracks))
    audit["version"] = 165
    audit["source"] = "botsort_by_class_60_repaired_v165"
    audit["derived_from"] = (
        "short_track_audit_v163.json minus exactly PTIT002 car ID3200 frame 937 and "
        "HUCE003 person ID24828 frame 883; deleting detections cannot introduce duplicates or invalid boxes"
    )
    OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "audit": str(OUT),
        "short_tracks": sum(v["short_track_count"] for v in audit["videos"].values()),
        "short_boxes": sum(v["short_box_count"] for v in audit["videos"].values()),
    }, indent=2))


if __name__ == "__main__":
    main()
