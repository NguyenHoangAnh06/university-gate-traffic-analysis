"""Create the conservative V232 decision from the cross-reviewed R27 pairs."""

import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
ROUND = GAP / "internal_gap_visual_review_v231_round27"
SOURCE = ROOT / "botsort_by_class_60_repaired_v231"
OUT = GAP / "gap_bridge_decision_v232.json"


def observations(video, track_ids):
    found = {int(tid): {} for tid in track_ids}
    path = SOURCE / f"{video}.jsonl"
    with path.open(encoding="utf-8") as stream:
        for frame, line in enumerate(stream):
            record = json.loads(line)
            if int(record.get("canonical_frame_index", -1)) != frame:
                raise AssertionError(f"Noncanonical frame {video}:{frame}")
            for row in record.get("detections", []):
                tid = row.get("track_id")
                if tid in found:
                    if frame in found[tid]:
                        raise AssertionError(f"Repeated ID {tid} in {video}:{frame}")
                    found[tid][frame] = row
    return found


def crosscheck(path, index):
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if int(doc.get("candidate_index", doc.get("index", -1))) != index:
        raise AssertionError(f"Unexpected candidate in {path}")
    if doc.get("verdict") not in {"SAME", "SAME_LIKELY"}:
        raise AssertionError(f"Candidate {index} is not cross-checked SAME")
    return doc


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    source_audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_audit.get("status") != "passed" or source_audit.get("version") != 231:
        raise AssertionError("V231 source integrity must pass")
    summary = json.loads((ROUND / "summary.json").read_text(encoding="utf-8-sig"))
    primary = json.loads((ROUND / "review_agent_03.json").read_text(encoding="utf-8-sig"))
    if summary.get("version") != 231 or summary.get("round") != 27 or len(summary.get("candidates", [])) != 20:
        raise AssertionError("Expected the complete R27 batch against V231")
    cases = {int(c["index"]): c for c in primary.get("cases", [])}
    if set(cases) != set(range(1, 21)):
        raise AssertionError("R27 primary review must cover all 20 pairs")
    verdicts = {i: c.get("verdict") for i, c in cases.items()}
    if Counter(verdicts.values()) != Counter({"DIFFERENT": 18, "SAME": 2}):
        raise AssertionError(f"Unexpected R27 primary verdict counts: {Counter(verdicts.values())}")

    check7 = crosscheck(ROUND / "crosscheck_r27_candidate07_agent01.json", 7)
    check8 = crosscheck(ROUND / "crosscheck_r27_candidate08_agent02.json", 8)
    for idx, check in ((7, check7), (8, check8)):
        if verdicts[idx] != "SAME":
            raise AssertionError(f"Primary reviewer did not mark R27 #{idx} SAME")
        if cases[idx].get("verdict") != "SAME":
            raise AssertionError(f"Unexpected primary verdict for R27 #{idx}")
    if (check7.get("video"), check7.get("class"), int(check7.get("old_id", -1)), int(check7.get("alternate_id", -1))) != ("vutm_001", "person", 48954, 47358):
        raise AssertionError("R27 #7 cross-check identity does not match the candidate")
    if (check8.get("video"), check8.get("class"), int(check8.get("old_id", -1)), int(check8.get("alternate_id", -1))) != ("hust_001", "person", 26196, 26076):
        raise AssertionError("R27 #8 cross-check identity does not match the candidate")

    pairs = []
    for idx, video, cls, old_id, alt_id, target_id, source_id in (
        (7, "vutm_001", "person", 48954, 47358, 48954, 47358),
        (8, "hust_001", "person", 26196, 26076, 26076, 26196),
    ):
        obs = observations(video, {old_id, alt_id})
        old, alt = obs[old_id], obs[alt_id]
        if not old or not alt or any(r.get("class") != cls for group in (old, alt) for r in group.values()):
            raise AssertionError(f"Unexpected full-lifetime data for R27 #{idx}")
        if idx == 7:
            overlap = sorted(set(old) & set(alt))
            if overlap or len(old) != 56 or len(alt) != 39:
                raise AssertionError("R27 #7 lifetime or co-visibility differs from review")
            remap_frames = sorted(alt)
            suppress_rows = []
        else:
            overlap = sorted(set(old) & set(alt))
            expected_overlap = [675, 676, 677, 678, 679, 680, 681, 683, 685]
            if overlap != expected_overlap or len(old) != 10 or len(alt) != 33:
                raise AssertionError("R27 #8 exact source overlap/lifetime differs from review")
            if sorted(set(old) - set(alt)) != [697]:
                raise AssertionError("R27 #8 expected one old-only observation at f697")
            suppress_rows = []
            for frame in overlap:
                duplicate, keeper = old[frame], alt[frame]
                if duplicate.get("class") != cls or keeper.get("class") != cls:
                    raise AssertionError(f"Class mismatch in R27 #8 at f{frame}")
                suppress_rows.append({
                    "frame": frame,
                    "class": cls,
                    "track_id": source_id,
                    "xyxy": duplicate["xyxy"],
                    "conf": duplicate.get("conf"),
                    "keeper_track_id": target_id,
                    "keeper_box": keeper["xyxy"],
                    "keeper_conf": keeper.get("conf"),
                })
            remap_frames = sorted(set(old) - set(alt))
        pairs.append({
            "review_candidate_index": idx,
            "video": video,
            "class": cls,
            "from_track_id": source_id,
            "to_track_id": target_id,
            "old_candidate_id": old_id,
            "alternate_candidate_id": alt_id,
            "remapped_frames": remap_frames,
            "remapped_observations": len(remap_frames),
            "overlap_frames_suppressed": overlap,
            "suppressed_rows": suppress_rows,
            "source_observation_counts": {str(old_id): len(old), str(alt_id): len(alt)},
            "crosscheck_file": ("crosscheck_r27_candidate07_agent01.json" if idx == 7 else "crosscheck_r27_candidate08_agent02.json"),
        })

    result = {
        "decision_version": 232,
        "source_label_version": 231,
        "target_label_version": 232,
        "review_batch": "internal_gap_visual_review_v231_round27",
        "reviewed_candidate_count": 20,
        "root_verdict_counts": {"DIFFERENT": 18, "SAME": 2, "HOLD": 0},
        "labels_updated": False,
        "review_method": "All 20 R27 pairs were visually reviewed. The two SAME pairs were independently cross-checked across their complete lifetimes; the other 18 pairs remain distinct. For HUST001, only the nine overlapping partial duplicate boxes are suppressed, and the sole old-only row at f697 is remapped to the continuous identity.",
        "candidate_adjudications": [
            {"index": i, "video": cases[i].get("video"), "class": cases[i].get("class"),
             "old_id": cases[i].get("old_id"), "alternate_id": cases[i].get("alternate_id"),
             "root_verdict": verdicts[i], "rationale": cases[i].get("rationale", "")}
            for i in range(1, 21)
        ],
        "applied_remaps": pairs,
        "root_source_crosscheck_note": "The HUST001 f697 row is present only under ID26196 in the source JSONL; it is not a simultaneous ID26076 row. It is remapped as a same-person continuation. The nine suppressed overlap rows are exactly f675-f681, f683, and f685.",
        "notes": "Conservative pseudo-label ID repair, not ground truth. All ambiguous pairs are preserved.",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": str(OUT), "verdicts": result["root_verdict_counts"],
                      "remapped": sum(x["remapped_observations"] for x in pairs),
                      "suppressed": sum(len(x["suppressed_rows"]) for x in pairs)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
