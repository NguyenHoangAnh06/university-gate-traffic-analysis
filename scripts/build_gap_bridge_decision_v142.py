"""Build and preflight seven independently reviewed local ID bridges for V142."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v141"
REVIEW = GAP / "internal_gap_visual_review_v137_round13"
REPORT = GAP / "long_gap_reacquisition_all_classes_v141.json"
OUTPUT = GAP / "gap_bridge_decision_v142.json"

# Only high-confidence, local bridges supported by source-frame review are listed.
PROPOSALS = [
    {
        "video": "huce_001", "class": "person", "old": 378, "alt": 60,
        "left": 18, "right": 45,
        "reviewers": ["round13 visual review", "round13 independent cross-review"],
        "reason": "Both reviewers follow the same green-clothed stationary person. Remap only observed alternate frames f19-37 and f39-44; leave f38 blank and keep all IDs local because they co-occur elsewhere.",
    },
    {
        "video": "neu_003", "class": "motorcycle", "old": 57733, "alt": 59209,
        "left": 1305, "right": 1324,
        "reviewers": ["round13 visual review", "round13 independent cross-review"],
        "reason": "Both reviewers match the rear-view scooter with red tail light and white plate on a smooth left/up trajectory. Remap only observed alternate detections f1306-1323.",
    },
    {
        "video": "ptit_001", "class": "car", "old": 4754, "alt": 5678,
        "left": 1827, "right": 1839,
        "reviewers": ["round13 visual review", "round13 independent cross-review"],
        "reason": "Both reviewers identify the same tiny white car behind the gate; the maroon car to the left is separate. Remap only observed alternate detections f1828-1838.",
    },
    {
        "video": "neu_002", "class": "motorcycle", "old": 47821, "alt": 48931,
        "left": 1276, "right": 1290,
        "reviewers": ["round13 visual review", "round13 independent cross-review"],
        "reason": "Both reviewers match the rear-view scooter with green-clad rider moving smoothly left/up. Remap only observed alternate detections f1277-1289.",
    },
    {
        "video": "hust_001", "class": "person", "old": 31560, "alt": 32142,
        "left": 866, "right": 907,
        "review_folder": "internal_gap_visual_review_v138_round14",
        "reviewers": ["round14 visual review", "round14 independent cross-review"],
        "reason": "Both reviewers follow the same person through the short gap; the alternate covers f867-901 and f904-905 only. Leave f902-903 and f906 unbridged because no alternate box exists there.",
    },
    {
        "video": "neu_003", "class": "motorcycle", "old": 50695, "alt": 48907,
        "left": 1111, "right": 1126,
        "review_folder": "internal_gap_visual_review_v138_round14",
        "reviewers": ["round14 visual review", "round14 independent cross-review"],
        "reason": "Both reviewers identify the same dark scooter/rear plate and smooth receding path. Keep the bridge local on observed alternate frames f1112-1125; IDs overlap at f1111 and nearby cyan scooter 47869 is separate.",
    },
    {
        "video": "neu_001", "class": "motorcycle", "old": 36151, "alt": 33457,
        "left": 888, "right": 900,
        "review_folder": "internal_gap_visual_review_v139_round15",
        "reviewers": ["round15 visual review", "round15 independent cross-review"],
        "reason": "Both reviewers identify the red-taillight/white-plate scooter. Old-ID boxes are nested fragments of the alternate full-body box at endpoints; remap only f889-899 and do not globally alias the IDs.",
    },
]


def find_candidate(summary, proposal):
    matches = [row for row in summary["candidates"]
               if (row["video"], row["class"], row["old_id"], row["alternate_id"],
                   row["left_frame"], row["right_frame"])
               == (proposal["video"], proposal["class"], proposal["old"], proposal["alt"],
                   proposal["left"], proposal["right"])]
    if len(matches) != 1:
        raise AssertionError(f"Expected one reviewed candidate, found {len(matches)}: {proposal}")
    return matches[0]


def main():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    bridges = []
    changed = set()
    total = 0
    for proposal in PROPOSALS:
        review_folder = proposal.get("review_folder", REVIEW.name)
        summary = json.loads((GAP / review_folder / "summary.json").read_text(encoding="utf-8"))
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
                if frame_i > max(frames + [proposal["left"], proposal["right"]]):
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
        "source_version": 141, "target_version": 142,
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
