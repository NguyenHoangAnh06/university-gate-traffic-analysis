"""Record conservative visual decisions for the V223 containment batch."""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v222"
BATCH = GAP / "short_track_containment_review_v223_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"

REMOVE = {
    1: (17815, 9985, [1622, 1623, 1624, 1625], "motorcycle"),
    3: (32515, 30811, [803], "motorcycle"),
    4: (53683, 52171, [1194], "motorcycle"),
    5: (56155, 55621, [1948], "motorcycle"),
    6: (41863, 36553, [1270, 1271], "motorcycle"),
    8: (40783, 39523, [1002], "motorcycle"),
    9: (6715, 5371, [150], "motorcycle"),
    11: (61327, 58381, [1874, 1875, 1876], "motorcycle"),
    12: (12211, 11239, [317], "motorcycle"),
    13: (61051, 60175, [1556], "motorcycle"),
    14: (73207, 72409, [1592, 1593], "motorcycle"),
    16: (61753, 58381, [1884, 1885], "motorcycle"),
    24: (16663, 15223, [405, 406, 407, 408], "motorcycle"),
    26: (4873, 2533, [92, 93, 94], "motorcycle"),
    32: (48666, 47490, [1292, 1293, 1294, 1295], "person"),
    33: (13104, 11820, [225, 226, 227, 228, 229], "person"),
    34: (32364, 32106, [481, 482, 483], "person"),
    38: (7356, 2790, [202, 203, 204, 205], "person"),
    39: (13938, 13422, [241, 242, 243, 244, 245], "person"),
    43: (32982, 27690, [919, 920, 921, 922, 923], "person"),
    44: (38664, 34974, [781, 782, 783], "person"),
    46: (80556, 75882, [1772, 1789, 1791], "person"),
    47: (81546, 75882, [1796], "person"),
}
PRESERVE = {43: [922]}


def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection(a, b):
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return width * height


def main():
    if OUTCOMES.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTCOMES}")
    integrity = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    summary = json.loads((BATCH / "summary.json").read_text(encoding="utf-8"))
    if integrity.get("status") != "passed" or integrity.get("version") != 222:
        raise AssertionError("V222 integrity must pass before adjudicating V223")
    if summary.get("source_version") != 222 or summary.get("version") != 223:
        raise AssertionError("Unexpected V223 source/batch version")
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if len(candidates) != 48 or summary.get("review_candidates") != 48:
        raise AssertionError(f"Expected the exact rendered batch of 48, got {len(candidates)}")

    source_frames = {}
    for index in REMOVE:
        video = candidates[index - 1]["video"]
        if video not in source_frames:
            path = SOURCE / f"{video}.jsonl"
            source_frames[video] = [json.loads(line) for line in path.open(encoding="utf-8")]

    outcomes = []
    counts = Counter()
    removed_rows = 0
    for index, candidate in enumerate(candidates, 1):
        candidate_frames = [int(frame) for frame in candidate["frames"]]
        if index in REMOVE:
            track_id, keeper_id, expected_candidate_frames, cls = REMOVE[index]
            if (int(candidate["track_id"]) != track_id
                    or int(candidate["keeper_track_id"]) != keeper_id
                    or candidate["class"] != cls
                    or candidate_frames != expected_candidate_frames):
                raise AssertionError(f"Candidate #{index} changed since visual review")
            preserve_frames = [int(frame) for frame in PRESERVE.get(index, [])]
            if not set(preserve_frames).issubset(candidate_frames):
                raise AssertionError(f"Preserved rows fall outside candidate #{index}")
            remove_frames = [frame for frame in candidate_frames if frame not in preserve_frames]
            ratios = []
            for frame in remove_frames:
                record = source_frames[candidate["video"]][frame]
                rows = [row for row in record["detections"] if row.get("track_id") is not None]
                target = [row for row in rows if int(row["track_id"]) == track_id]
                keeper = [row for row in rows if int(row["track_id"]) == keeper_id]
                if len(target) != 1 or len(keeper) != 1:
                    raise AssertionError(f"Missing/duplicate target or keeper at #{index}, frame {frame}")
                if target[0]["class"] != cls or keeper[0]["class"] != cls:
                    raise AssertionError(f"Class mismatch at #{index}, frame {frame}")
                if target[0]["xyxy"] != candidate["boxes"][candidate_frames.index(frame)]:
                    raise AssertionError(f"Candidate box changed at #{index}, frame {frame}")
                ratio = intersection(target[0]["xyxy"], keeper[0]["xyxy"]) / max(1.0, box_area(target[0]["xyxy"]))
                ratios.append(ratio)
            for frame in preserve_frames:
                record = source_frames[candidate["video"]][frame]
                rows = [row for row in record["detections"] if row.get("track_id") is not None]
                if not any(int(row["track_id"]) == track_id and row["class"] == cls for row in rows):
                    raise AssertionError(f"Preserved candidate row missing at #{index}, frame {frame}")
                if any(int(row["track_id"]) == keeper_id for row in rows):
                    raise AssertionError(f"Unexpected keeper at preserved row #{index}, frame {frame}")
            if min(ratios) < 0.90:
                raise AssertionError(f"Containment evidence changed at candidate #{index}: {ratios}")
            verdict = "PARTIAL_REMOVE_TRACKED" if preserve_frames else "REMOVE_TRACKED"
            evidence = (
                "Three independent read-only reviewers and root cross-check of contact/focus sequences confirm the candidate "
                f"is a duplicate sub-box of the same visible {cls} as keeper ID {keeper_id} in every removal frame. "
                f"Per-frame candidate containment is {min(ratios):.3f}-{max(ratios):.3f}; preserve the longer keeper."
            )
            if preserve_frames:
                evidence += (
                    f" Keep candidate frame(s) {preserve_frames}: the keeper has no same-frame box there, "
                    "so the remaining standalone row is not proven duplicate."
                )
            counts[verdict] += 1
            removed_rows += len(remove_frames)
            keeper_out = keeper_id
        else:
            verdict = "HOLD"
            remove_frames = []
            keeper_out = int(candidate["keeper_track_id"])
            evidence = (
                "Reviewed the candidate/keeper focus sequence and contact page. Containment alone does not prove identity; "
                "the crop shows adjacent objects, crowding, occlusion, or insufficient detail. Preserve all candidate rows."
            )
            counts[verdict] += 1
        outcomes.append({
            "review_index": index,
            "video": candidate["video"],
            "class": candidate["class"],
            "track_id": int(candidate["track_id"]),
            "keeper_track_id": keeper_out,
            "candidate_frames": candidate_frames,
            "initial_verdict": "PENDING_VISUAL_REVIEW",
            "root_verdict": verdict,
            "root_remove_tracked_frames": remove_frames,
            "root_remove_untracked_rows": [],
            "root_evidence": evidence,
        })

    if (counts["REMOVE_TRACKED"], counts["PARTIAL_REMOVE_TRACKED"], counts["HOLD"], removed_rows) != (22, 1, 25, 59):
        raise AssertionError(f"Unexpected decisions: {dict(counts)}, removed rows={removed_rows}")
    result = {
        "review_batch": "short_track_containment_review_v223_batch1",
        "selection_source_version": 222,
        "adjudication_source_version": 222,
        "target_label_version": 223,
        "reviewed_tracklet_count": 48,
        "root_verdict_counts": dict(counts),
        "review_method": (
            "The scan nominated 1-5-box tracks nested in longer same-class tracks; geometry was only a review filter. "
            "Three independent read-only reviewers inspected disjoint ranges; root cross-checked all proposed removals. "
            "Only visually confirmed same-object duplicate sub-box rows were selected. Candidate #43 frame 922 remains "
            "because its longer keeper has no same-frame detection; other ambiguous cases are HOLD. This is pseudo-label cleanup, not ground truth."
        ),
        "expected_removed_tracked_rows": removed_rows,
        "reviewed_outcomes": outcomes,
    }
    OUTCOMES.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "outcomes": len(outcomes), "verdicts": dict(counts), "removed_rows": removed_rows, "path": str(OUTCOMES)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
