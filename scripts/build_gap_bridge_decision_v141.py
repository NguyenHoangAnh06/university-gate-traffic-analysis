"""Build and preflight six independently reviewed local ID bridges for V141."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v140"
REVIEW = GAP / "internal_gap_visual_review_v136_round12"
REPORT = GAP / "long_gap_reacquisition_all_classes_v140.json"
OUTPUT = GAP / "gap_bridge_decision_v141.json"

# Only high-confidence, local bridges supported by source-frame review are listed.
PROPOSALS = [
    {
        "video": "neu_003", "class": "motorcycle", "old": 57793, "alt": 58741,
        "left": 1297, "right": 1311,
        "reviewers": ["round12 visual review", "independent cross-review"],
        "reason": "Both reviewers identify the same small dark scooter with a white rear plate by the sign; keeper boxes at f1297/f1311 continue the same path and no competitor occupies its footprint. Remap only alternate observations f1298-1310.",
    },
    {
        "video": "ptit_001", "class": "car", "old": 2732, "alt": 2714,
        "left": 656, "right": 667,
        "reviewers": ["round12 visual review", "independent cross-review"],
        "reason": "Both reviewers identify the same small white car behind the gate; old/alternate detections overlap it at f654-656 and the keeper resumes at f667. The maroon car to the left is separate. Remap only f657-666.",
    },
    {
        "video": "hust_002", "class": "motorcycle", "old": 20431, "alt": 19441,
        "left": 1806, "right": 1825,
        "reviewers": ["round12 visual review", "independent cross-review"],
        "reason": "Both reviewers identify the same far-right partially clipped stationary motorcycle. Remap only observed alternate detections f1807-1813 and f1815-1824; leave f1814 unbridged because there is no alternate box, and keep all co-present rows elsewhere.",
    },
    {
        "video": "vutm_002", "class": "motorcycle", "old": 8005, "alt": 4897,
        "left": 226, "right": 290,
        "review_folder": "internal_gap_visual_review_v137_round13",
        "reviewers": ["round13 visual review", "independent cross-review"],
        "reason": "Both reviewers identify the same blue/white parked scooter behind the fence. Old and alternate detections overlap on that bike at the same local ROI; neighboring parked motorcycles are distinct. Remap only f227-289 and do not globally merge the ID lifetimes.",
    },
    {
        "video": "vutm_001", "class": "person", "old": 48954, "alt": 50346,
        "left": 994, "right": 1021,
        "review_folder": "internal_gap_visual_review_v137_round13",
        "reviewers": ["round13 visual review", "independent cross-review"],
        "reason": "Both reviewers identify the same green-shirted person seated/leaning on the scooter. Appearance and position remain consistent through f995-1020; no competing person or reuse conflict at this ROI. Remap only these 26 observed alternate boxes.",
    },
    {
        "video": "vutm_001", "class": "person", "old": 86316, "alt": 85476,
        "left": 1715, "right": 1737,
        "review_folder": "internal_gap_visual_review_v138_round14",
        "reviewers": ["round14 visual review", "independent cross-review"],
        "reason": "Both reviewers identify the same seated/leaning green-shirted person on the scooter; alternate is a nested upper-body box and keeper is the taller full-person box. Position stays continuous to the keeper reappearance at f1737, with no alt-ID reuse. Remap only f1716-1736.",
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
        "source_version": 140, "target_version": 141,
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
