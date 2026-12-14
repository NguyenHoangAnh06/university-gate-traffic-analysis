"""Derive V169's short-track inventory after reviewed removals and class/ID remap."""

import copy
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13" / "gap_redetection_review"
SOURCE = ROOT / "short_track_audit_v167.json"
OUT = ROOT / "short_track_audit_v169.json"
REMOVALS = {
    "neu_001": (1748, "car", [675, 676]),
    "neu_002": (82, "truck", [665]),
    "vutm_001": (1313, "bicycle", [2709]),
}


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    audit = copy.deepcopy(json.loads(SOURCE.read_text(encoding="utf-8")))
    if audit.get("version") != 167:
        raise AssertionError("Expected V167 short-track audit")
    for video_id, (track_id, cls, frames) in REMOVALS.items():
        video = audit["videos"][video_id]
        matches = [track for track in video["short_tracks"] if int(track["track_id"]) == track_id]
        if len(matches) != 1 or matches[0]["class"] != cls or matches[0]["frames"] != frames:
            raise AssertionError(f"Expected {video_id} {cls} ID{track_id} at {frames}")
        video["short_tracks"] = [track for track in video["short_tracks"] if int(track["track_id"]) != track_id]
    if any(int(track["track_id"]) == 83293 for video in audit["videos"].values() for track in video["short_tracks"]):
        raise AssertionError("Expected remap target ID83293 to be a long track, outside the 1–5-box inventory")
    for entry in audit["videos"].values():
        tracks = entry["short_tracks"]
        entry["short_track_count"] = len(tracks)
        entry["short_box_count"] = sum(len(track["detections"]) for track in tracks)
        entry["track_counts_by_class"] = dict(Counter(track["class"] for track in tracks))
        entry["box_counts_by_class"] = dict(Counter(d["class"] for track in tracks for d in track["detections"]))
        entry["track_counts_by_length"] = dict(Counter(str(len(track["detections"])) for track in tracks))
    audit["version"] = 169
    audit["source"] = "botsort_by_class_60_repaired_v169"
    audit["derived_from"] = (
        "short_track_audit_v167.json minus short track NEU001 car ID1748 and NEU002 truck ID82, "
        "plus VUTM001 bicycle ID1313 observation remapped into long motorcycle ID83293"
    )
    OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "audit": str(OUT),
        "short_tracks": sum(v["short_track_count"] for v in audit["videos"].values()),
        "short_boxes": sum(v["short_box_count"] for v in audit["videos"].values()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
