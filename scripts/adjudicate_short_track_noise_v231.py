"""Adjudicate V231 sparse-track candidates after independent visual review."""

import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BATCH = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v231_batch1"
OUT = BATCH / "review_outcomes.json"
TREE_ROWS = [
    {"frame": 1239, "class": "person", "track_id": None, "conf": 0.4902, "xyxy": [1401.0, 344.5, 1421.0, 386.5]},
    {"frame": 1240, "class": "person", "track_id": 21450, "conf": 0.6372, "xyxy": [1404.0, 344.0, 1424.0, 386.5]},
    {"frame": 1241, "class": "person", "track_id": None, "conf": 0.1339, "xyxy": [1414.0, 342.5, 1426.0, 385.5]},
    {"frame": 1242, "class": "person", "track_id": None, "conf": 0.3337, "xyxy": [1419.0, 342.0, 1431.0, 385.0]},
]


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    candidates = json.loads((BATCH / "review_candidates.json").read_text(encoding="utf-8"))
    if len(candidates) != 47:
        raise AssertionError(f"Expected 47 candidates, got {len(candidates)}")
    doc1 = json.loads((BATCH / "review_outcomes_agent01.json").read_text(encoding="utf-8-sig"))
    doc2 = json.loads((BATCH / "review_outcomes_agent02.json").read_text(encoding="utf-8-sig"))
    review_map = {}
    for doc, rows, lo, hi in (
        (doc1, doc1["outcomes"], 1, 24),
        (doc2, doc2["candidates"], 25, 47),
    ):
        for row in rows:
            index = int(row["index"])
            if index < lo or index > hi or index in review_map:
                raise AssertionError(f"Invalid or duplicate review index {index}")
            review_map[index] = {"verdict": row["verdict"], "reviewer": doc.get("reviewer", "reviewer"), "evidence": row.get("evidence", "")}
    if set(review_map) != set(range(1, 48)):
        raise AssertionError("All 47 candidates must have reviewer outcomes")
    if review_map[24]["verdict"] != "REMOVE" or any(review_map[i]["verdict"] != "HOLD" for i in set(review_map) - {24}):
        raise AssertionError("Expected only candidate #24 to propose removal")
    target = candidates[23]
    if (target["video"], target["class"], int(target["track_id"]), target["frames"], target["boxes"]) != (
        "hust_002", "person", 21450, [1240], [[1404.0, 344.0, 1424.0, 386.5]]
    ):
        raise AssertionError("V231 #24 differs from the reviewed tree-background candidate")
    outcomes = []
    for index, item in enumerate(candidates, 1):
        is_target = index == 24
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
            "root_remove_tracked_rows": [TREE_ROWS[1]] if is_target else [],
            "root_remove_untracked_rows": ([TREE_ROWS[0], TREE_ROWS[2], TREE_ROWS[3]] if is_target else []),
            "root_evidence": (
                "A five-frame source crop shows the same fixed white/black sticker or reflective patch on the tree trunk at f1239-f1242. The four person boxes, including the tracked f1240 row, remain on that immobile patch; no human silhouette or moving person appears in the box. Remove only these four exact person rows."
                if is_target else "Independent visual review found a plausible real, occluded, truncated, or ambiguous object; track length alone is not deletion evidence."
            ),
        })
    counts = Counter(x["root_verdict"] for x in outcomes)
    result = {
        "review_batch": "short_track_noise_review_v231_batch1",
        "selection_source_version": 231,
        "adjudication_source_version": 231,
        "target_label_version": 232,
        "labels_updated": False,
        "reviewed_tracklet_count": len(outcomes),
        "root_verdict_counts": dict(counts),
        "review_method": "Two independent reviewers screened all 47 candidates; root checked the sole proposed removal on an enlarged crop and the five-frame source sequence. The single tracked person-class hit was one of four detections on the same fixed tree sticker across adjacent frames; remove those four exact rows and hold the other 46 candidates.",
        "expected_removed_tracked_rows": 1,
        "expected_removed_untracked_rows": 3,
        "expected_removed_total_rows": 4,
        "reviewed_outcomes": outcomes,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "verdicts": dict(counts), "removed_rows": 4, "path": str(OUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
