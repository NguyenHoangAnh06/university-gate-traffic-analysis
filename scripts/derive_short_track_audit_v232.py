"""Carry forward the sparse-track inventory after full-length ID repairs."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = GAP / "short_track_audit_v231.json"
OUT = GAP / "short_track_audit_v232.json"
MERGED_IDS = {"vutm_001": {48954, 47358}, "hust_001": {26196, 26076}}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    audit = json.loads(SOURCE.read_text(encoding="utf-8-sig"))
    if audit.get("version") != 231 or audit.get("source") != "botsort_by_class_60_repaired_v231":
        raise AssertionError("Expected the V231 short-track inventory")
    for video, entry in audit["videos"].items():
        listed = {int(t["track_id"]) for t in entry.get("short_tracks", [])}
        overlap = listed & MERGED_IDS.get(video, set())
        if overlap:
            raise AssertionError(f"A merged track appears in the 1-5-box inventory: {video} {overlap}")
    result = copy.deepcopy(audit)
    result["version"] = 232
    result["source"] = "botsort_by_class_60_repaired_v232"
    result["derived_from"] = (
        "V231 short-track audit carried forward unchanged: all R27 merged IDs had more than five observations, "
        "and the nine removed rows were duplicate observations on those longer tracks."
    )
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "audit": str(OUT),
        "short_tracks": sum(v["short_track_count"] for v in result["videos"].values()),
        "short_boxes": sum(v["short_box_count"] for v in result["videos"].values()),
        "inventory_unchanged": True,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
