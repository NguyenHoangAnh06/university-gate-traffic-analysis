"""Adjudicate V230 1-5-box candidates after independent review and root cross-check."""

import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BATCH = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v230_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUT = BATCH / "review_outcomes.json"
TARGET = {
    "video": "huce_002",
    "class": "motorcycle",
    "track_id": 32953,
    "candidate_frames": [1774, 1775],
}
UNTRACKED_FP = {"frame": 1773, "class": "motorcycle", "track_id": None, "conf": 0.459, "xyxy": [124.1, 772.0, 176.4, 860.0]}


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if len(candidates) != 50:
        raise AssertionError(f"Expected 50 candidates, got {len(candidates)}")
    review_map = {}
    for filename, key, lower, upper in (
        ("review_outcomes_agent01.json", "outcomes", 1, 17),
        ("review_outcomes_agent02.json", "candidates", 18, 34),
        ("review_outcomes_agent03.json", "outcomes", 35, 50),
    ):
        doc = json.loads((BATCH / filename).read_text(encoding="utf-8-sig"))
        for result in doc[key]:
            idx = int(result["index"])
            if idx < lower or idx > upper or idx in review_map:
                raise AssertionError(f"Invalid or duplicate reviewer index {idx} in {filename}")
            review_map[idx] = {"verdict": result["verdict"], "reviewer": doc.get("reviewer", filename), "evidence": result.get("evidence", "")}
    if set(review_map) != set(range(1, 51)):
        raise AssertionError("All 50 candidates must have an independent review")
    if review_map[12]["verdict"] != "REMOVE" or any(review_map[i]["verdict"] != "HOLD" for i in set(range(1, 51)) - {12}):
        raise AssertionError("Expected only reviewer #12 to propose a removal")
    candidate = candidates[11]
    if (candidate["video"], candidate["class"], int(candidate["track_id"]), candidate["frames"]) != ("huce_002", "motorcycle", 32953, [1774, 1775]):
        raise AssertionError("V230 #12 no longer matches the reviewed candidate")
    outcomes = []
    for index, item in enumerate(candidates, 1):
        is_target = index == 12
        outcomes.append({
            "review_index": index,
            "video": item["video"],
            "class": item["class"],
            "track_id": int(item["track_id"]),
            "candidate_frames": [int(f) for f in item["frames"]],
            "assigned_reviewer": review_map[index]["reviewer"],
            "reviewer_verdict": review_map[index]["verdict"],
            "root_cross_checked": True,
            "root_verdict": "REMOVE" if is_target else "HOLD",
            "root_remove_tracked_rows": ([
                {"frame": 1774, "class": "motorcycle", "conf": 0.5, "xyxy": [124.9, 770.0, 180.1, 860.0], "track_id": 32953},
                {"frame": 1775, "class": "motorcycle", "conf": 0.1531, "xyxy": [126.9, 754.0, 179.5, 860.0], "track_id": 32953},
            ] if is_target else []),
            "root_remove_untracked_rows": [UNTRACKED_FP] if is_target else [],
            "root_evidence": (
                "The two tracked motorcycle boxes sit on the white-shirt pedestrian's arm/torso and move with that person; no motorcycle silhouette is inside them. The immediately preceding f1773 untracked motorcycle box has the same location/shape and overlaps the same pedestrian. Remove only these three exact motorcycle rows; retain neighboring person and motorcycle detections."
                if is_target else "Independent reviewer found a plausible real, occluded, truncated, or ambiguous object; short track length alone is not deletion evidence."
            ),
        })
    counts = Counter(x["root_verdict"] for x in outcomes)
    result = {
        "review_batch": "short_track_noise_review_v230_batch1",
        "selection_source_version": 229,
        "adjudication_source_version": 230,
        "target_label_version": 231,
        "labels_updated": False,
        "reviewed_tracklet_count": 50,
        "root_verdict_counts": dict(counts),
        "review_method": "Three independent reviewers screened disjoint batches; root inspected the only proposed removal at full crop resolution and checked neighboring labels/frames. The tracked motorcycle-class boxes overlap the same pedestrian; root also identified the matching untracked false positive one frame earlier. All other 49 tracklets remain HOLD.",
        "expected_removed_tracked_rows": 2,
        "expected_removed_untracked_rows": 1,
        "expected_removed_total_rows": 3,
        "reviewed_outcomes": outcomes,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "verdicts": dict(counts), "removed_rows": 3, "path": str(OUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
