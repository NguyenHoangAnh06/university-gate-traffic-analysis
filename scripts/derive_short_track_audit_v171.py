"""Derive V171's 1–5-box inventory after removing the reviewed sign false positive."""

import copy
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13" / "gap_redetection_review"
SOURCE = ROOT / "short_track_audit_v169.json"
OUT = ROOT / "short_track_audit_v171.json"


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    audit = copy.deepcopy(json.loads(SOURCE.read_text(encoding="utf-8")))
    if audit.get("version") != 169:
        raise AssertionError("Expected V169 short-track audit")
    video = audit["videos"]["neu_003"]
    matches = [track for track in video["short_tracks"] if int(track["track_id"]) == 202]
    if len(matches) != 1 or matches[0]["class"] != "truck" or matches[0]["frames"] != [1566, 1567]:
        raise AssertionError("Expected NEU003 truck ID202 at frames 1566–1567")
    video["short_tracks"] = [track for track in video["short_tracks"] if int(track["track_id"]) != 202]
    for entry in audit["videos"].values():
        tracks = entry["short_tracks"]
        entry["short_track_count"] = len(tracks)
        entry["short_box_count"] = sum(len(track["detections"]) for track in tracks)
        entry["track_counts_by_class"] = dict(Counter(track["class"] for track in tracks))
        entry["box_counts_by_class"] = dict(Counter(d["class"] for track in tracks for d in track["detections"]))
        entry["track_counts_by_length"] = dict(Counter(str(len(track["detections"])) for track in tracks))
    audit["version"] = 171
    audit["source"] = "botsort_by_class_60_repaired_v171"
    audit["derived_from"] = (
        "short_track_audit_v169.json minus only NEU003 truck ID202 frames 1566–1567; "
        "the additional six untracked sign hypotheses removed do not affect the track inventory"
    )
    OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "audit": str(OUT),
        "short_tracks": sum(v["short_track_count"] for v in audit["videos"].values()),
        "short_boxes": sum(v["short_box_count"] for v in audit["videos"].values()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
