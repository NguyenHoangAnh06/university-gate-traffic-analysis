"""Carry the V229 short-track inventory forward after a long-track-only merge."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
GAP = PROJECT / "review" / "tracker_all13" / "gap_redetection_review"
SOURCE = GAP / "short_track_audit_v229.json"
OUT = GAP / "short_track_audit_v230.json"


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    audit = copy.deepcopy(json.loads(SOURCE.read_text(encoding="utf-8")))
    if audit.get("version") != 229 or audit.get("source") != "botsort_by_class_60_repaired_v229":
        raise AssertionError("Expected V229 short-track inventory")
    short_tracks = audit["videos"]["hust_002"]["short_tracks"]
    if any(int(track["track_id"]) in {6073, 7645} for track in short_tracks):
        raise AssertionError("The R26 merged IDs must not appear in the 1-5-box track inventory")
    if (sum(v["short_track_count"] for v in audit["videos"].values()),
            sum(v["short_box_count"] for v in audit["videos"].values())) != (8987, 24234):
        raise AssertionError("V229 short-track inventory totals changed unexpectedly")
    audit["version"] = 230
    audit["source"] = "botsort_by_class_60_repaired_v230"
    audit["derived_from"] = "short_track_audit_v229.json; R26 only changes the longer HUST002 motorcycle IDs 6073/7645, so the audited 1-5-box inventory is unchanged"
    OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "audit": str(OUT),
        "short_tracks": sum(v["short_track_count"] for v in audit["videos"].values()),
        "short_boxes": sum(v["short_box_count"] for v in audit["videos"].values()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
