"""Build and preflight three independently reviewed local ID bridges for V137."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v136"
REVIEW = GAP / "internal_gap_visual_review_v133_round10"
REPORT = GAP / "long_gap_reacquisition_all_classes_v136.json"
OUTPUT = GAP / "gap_bridge_decision_v137.json"

# Only high-confidence, local bridges supported by source-frame review are listed.
PROPOSALS = [
    {
        "video": "vutm_002", "class": "motorcycle", "old": 71719, "alt": 81169,
        "left": 2417, "right": 2497,
        "reviewers": ["round10 visual review", "independent cross-review"],
        "reason": "Both reviewers identify the same stationary black/white motorcycle by its distinctive white panel and location. Remap only alternate observations f2418-2496; keep co-present detections at f2497 unchanged to avoid a same-frame ID collision and leave all later lifetime history separate.",
    },
    {
        "video": "vutm_001", "class": "person", "old": 22152, "alt": 24618,
        "left": 482, "right": 510,
        "reviewers": ["round10 visual review", "independent cross-review"],
        "reason": "Both reviewers identify the same seated green-shirted person on the green motorcycle throughout f483-509, between keeper boxes at f482 and f510. No nearby tracked person competitor or ID reuse was found; remap only the 27 observed alternate detections.",
    },
    {
        "video": "neu_001", "class": "person", "old": 54024, "alt": 51834,
        "left": 902, "right": 928,
        "reviewers": ["round10 visual review", "independent cross-review"],
        "reason": "Both reviewers see one person moving continuously from the old box at f902 through alternate boxes f903-927 to the old ID at f928. Nearby tracked IDs 51210 and 54654 are different people/riders; no ID reuse was found. Remap only the 25 observed alternate detections.",
    },
]


def find_candidate(summary, proposal):
    matches = [row for row in summary["candidates"]
               if (row["video"], row["class"], row["old_id"], row["alternate_id"],
                   row["left_frame"], row["right_frame"])
               == (proposal["video"], proposal["class"], proposal["old"], proposal["alt"],
                   proposal["left"], proposal["right"])]
    if len(matches) != 1:
        raise AssertionError(f"Expected one reviewed round10 candidate, found {len(matches)}: {proposal}")
    return matches[0]


def main():
    summary = json.loads((REVIEW / "summary.json").read_text(encoding="utf-8"))
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    bridges = []
    changed = set()
    total = 0
    for proposal in PROPOSALS:
        candidate = find_candidate(summary, proposal)
        gaps = report["videos"][proposal["video"]]["same_id_long_gaps"]
        matches = [gap for gap in gaps if gap["track_id"] == proposal["old"]
                   and gap["left_frame"] == proposal["left"]
                   and gap["right_frame"] == proposal["right"]
                   and gap["class"] == proposal["class"]]
        if len(matches) != 1:
            raise AssertionError(f"Gap report does not uniquely match {proposal}")
        alternatives = [alt for alt in matches[0]["same_class_alternative_ids_inside_bridge"]
                        if alt["track_id"] == proposal["alt"]]
        if len(alternatives) != 1:
            raise AssertionError(f"Alternate track not unique in gap report: {proposal}")
        frames = sorted({int(row["frame"]) for row in alternatives[0]["frames"]})
        if not frames:
            raise AssertionError(f"No observed alternate boxes: {proposal}")
        label_path = SOURCE / f"{proposal['video']}.jsonl"
        by_frame = {}
        with label_path.open(encoding="utf-8") as stream:
            for frame_i, line in enumerate(stream):
                if frame_i in frames or frame_i in (proposal["left"], proposal["right"]):
                    by_frame[frame_i] = json.loads(line)["detections"]
                if frame_i > max(frames):
                    break
        left = [row for row in by_frame[proposal["left"]]
                if row.get("track_id") == proposal["old"] and row.get("class") == proposal["class"]]
        right = [row for row in by_frame[proposal["right"]]
                 if row.get("track_id") == proposal["old"] and row.get("class") == proposal["class"]]
        if len(left) != 1 or len(right) != 1:
            raise AssertionError(f"Old ID missing at a bridge endpoint: {proposal}")
        for frame in frames:
            rows = by_frame[frame]
            alt_rows = [row for row in rows if row.get("track_id") == proposal["alt"]]
            if len(alt_rows) != 1 or alt_rows[0].get("class") != proposal["class"]:
                raise AssertionError(f"Expected one alternate box of the right class at {proposal['video']}:{frame}")
            if any(row.get("track_id") == proposal["old"] for row in rows):
                raise AssertionError(f"Keeper/alternate co-presence inside local bridge: {proposal['video']}:{frame}")
            changed.add((proposal["video"], frame))
        total += len(frames)
        bridges.append({
            "video": proposal["video"], "class": proposal["class"],
            "from_track_id": proposal["alt"], "to_track_id": proposal["old"],
            "left_frame": proposal["left"], "frames": frames,
            "right_frame": proposal["right"], "expected_observations": len(frames),
            "visual_review_status": "accepted_local_bridge_after_review",
            "reviewers": proposal["reviewers"], "reason": proposal["reason"],
        })

    decision = {
        "source_version": 136, "target_version": 137,
        "reviewed_bridges": bridges,
        "reviewed_suppressions": [], "association_remaps": [],
        "expected_remapped_observations": total,
        "expected_removed_rows": 0,
        "expected_remapped_associations": 0,
        "expected_changed_video_frame_pairs": len(changed),
        "preflight": {
            "visual_review_cases": len(PROPOSALS), "exact_source_observations": total,
            "keeper_alternate_collisions_inside_bridges": 0,
            "synthetic_boxes": 0,
        },
    }
    OUTPUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "preflight_passed", "bridges": len(bridges),
                      "remapped_observations": total, "changed_frame_pairs": len(changed),
                      "decision": str(OUTPUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
