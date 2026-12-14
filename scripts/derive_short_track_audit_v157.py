"""Derive V157 short-track counts after two exact reviewed track removals."""

import copy
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13" / "gap_redetection_review"
SOURCE = ROOT / "short_track_audit_v154.json"
OUT = ROOT / "short_track_audit_v157.json"
REMOVALS = {"vutm_001": {3326: ("car", [1790, 1791])}, "neu_002": {136: ("truck", [1157, 1158, 1159])}}


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    audit = copy.deepcopy(json.loads(SOURCE.read_text(encoding="utf-8")))
    if audit.get("version") != 154:
        raise AssertionError("Expected V154 audit")
    removed_rows = 0
    for video_name, tracks_to_remove in REMOVALS.items():
        video = audit["videos"][video_name]
        for track_id, (expected_class, expected_frames) in tracks_to_remove.items():
            matches = [track for track in video["short_tracks"] if int(track["track_id"]) == track_id]
            if len(matches) != 1:
                raise AssertionError(f"Expected one audit track {video_name}:{track_id}")
            track = matches[0]
            frames = [int(f) for f in track["frames"]]
            if track["class"] != expected_class or frames != expected_frames or len(track["detections"]) != len(expected_frames):
                raise AssertionError(f"Unexpected audited track {video_name}:{track_id}")
            video["short_tracks"] = [row for row in video["short_tracks"] if int(row["track_id"]) != track_id]
            removed_rows += len(expected_frames)

    for video in audit["videos"].values():
        tracks = video["short_tracks"]
        video["short_track_count"] = len(tracks)
        video["short_box_count"] = sum(len(track["detections"]) for track in tracks)
        video["track_counts_by_class"] = dict(Counter(track["class"] for track in tracks))
        video["box_counts_by_class"] = dict(Counter(d["class"] for track in tracks for d in track["detections"]))
        video["track_counts_by_length"] = dict(Counter(str(len(track["detections"])) for track in tracks))
    audit["version"] = 157
    audit["source"] = "botsort_by_class_60_repaired_v157"
    audit["derived_from"] = (
        "short_track_audit_v154.json minus exactly VUTM001 car ID3326 (2 rows) and "
        "NEU002 truck ID136 (3 rows); deleting detections cannot introduce duplicate or invalid boxes"
    )
    OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "audit": str(OUT), "removed_rows": removed_rows,
        "short_tracks": sum(v["short_track_count"] for v in audit["videos"].values()),
        "short_boxes": sum(v["short_box_count"] for v in audit["videos"].values()),
    }, indent=2))


if __name__ == "__main__":
    main()
