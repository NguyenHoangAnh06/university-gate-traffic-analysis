"""Record the manual review of the V162 ranked short-track sample."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13" / "gap_redetection_review"
BATCH = ROOT / "short_track_noise_review_v162_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"
NOTES = BATCH / "review_notes.md"


def main():
    if OUTCOMES.exists() and OUTCOMES.stat().st_size > 100:
        raise FileExistsError(f"Refusing to overwrite reviewed outcomes: {OUTCOMES}")

    verdicts = {
        1: ("KEEP_REAL_OBJECT", "Person/rider silhouette is visible on the roadway; retain despite one sampled box."),
        2: ("KEEP_REAL_OBJECT", "Small pedestrian-like figure is visible behind the gate; low-light crop limits box precision."),
        3: ("KEEP_REAL_OBJECT", "A distant two-wheeler is present at the marked road position."),
        4: ("CLEAR_FALSE_POSITIVE", "The person box lands on a fixed storefront sign/detail; there is no human silhouette inside it."),
        5: ("KEEP_REAL_OBJECT", "A person is visible beside/on a motorcycle in the crowded curb area."),
        6: ("KEEP_REAL_OBJECT", "A standing/walking person is visible among the parked motorcycles."),
        7: ("KEEP_PROBABLE_PERSON_ID_FRAGMENT", "The source sequence shows a small person-like figure; nearby frames carry an almost identical person box under ID 47730, so this singleton is likely an ID fragmentation, not fixed background."),
        8: ("KEEP_UNCERTAIN_REAL_MOTORCYCLE", "A small object consistent with a parked motorcycle is visible in the same position in both frames; detail is too low to call it noise."),
        9: ("KEEP_REAL_OBJECT", "A pedestrian is visible at the left edge; the box is clipped by the image border."),
        10: ("KEEP_UNCERTAIN_TINY_VEHICLE", "A tiny vehicle-like region is present in traffic, but the crop is too small to separate car from two-wheeler or artifact; do not delete as noise on this evidence."),
        11: ("KEEP_UNCERTAIN_TINY_VEHICLE", "A tiny vehicle-like region is present in traffic, but the crop is too small to classify confidently; do not delete as noise on this evidence."),
        12: ("KEEP_REAL_OBJECT", "A pedestrian is visible behind the foreground car."),
        13: ("KEEP_REAL_OBJECT", "A person/rider is visible among the motorcycles; partial occlusion explains the small box."),
        14: ("KEEP_REAL_OBJECT_CLASS_UNCERTAIN", "A real vehicle is clipped at the left border; the motorcycle class may be wrong, but this is not an empty-background false positive."),
        15: ("KEEP_REAL_OBJECT", "A person/rider is partly occluded by a car; the person-like silhouette persists in both frames."),
        16: ("KEEP_PROBABLE_BICYCLE", "A two-wheeler is visible behind the tree/gate; retain, with class and box extent uncertain at this resolution."),
        17: ("KEEP_PROBABLE_BICYCLE", "A small two-wheeler/rider is visible near the curb; retain despite a single frame."),
        18: ("KEEP_REAL_VEHICLE_CLASS_UNCERTAIN", "A white road vehicle is clearly present; truck-versus-car class is uncertain, but it is not a background false positive."),
        19: ("KEEP_REAL_VEHICLE", "A vehicle is visible behind the tree at the image edge in both frames."),
        20: ("KEEP_REAL_BUS_LOCALIZATION_ERROR", "The bus is real, but the two boxes cover only part of the bus and include excess background; this is a box-quality issue, not a false positive."),
    }

    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if len(candidates) != 20 or set(verdicts) != {x["review_index"] for x in candidates}:
        raise AssertionError("Expected exactly the 20 reviewed V162 candidates")

    reviewed = []
    for row in candidates:
        verdict, evidence = verdicts[row["review_index"]]
        row["verdict"] = verdict
        row["evidence"] = evidence
        reviewed.append({
            "review_index": row["review_index"], "video": row["video"],
            "track_id": row["track_id"], "class": row["class"],
            "frames": row["frames"], "verdict": verdict, "evidence": evidence,
            "review_image": f"focus_tracks/track_{row['review_index']:02d}_{row['video']}_id{row['track_id']}.jpg",
        })
    CANDIDATES.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
    OUTCOMES.write_text(json.dumps({
        "batch": "short_track_noise_review_v162_batch1",
        "source_version": 161,
        "reviewed_tracks": len(reviewed),
        "clear_false_positives": sum(x["verdict"] == "CLEAR_FALSE_POSITIVE" for x in reviewed),
        "reviewed": reviewed,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    notes = [
        "# V162 short-track visual review",
        "",
        "Reviewed all 20 ranked candidates using source frames and enlarged crops; checked adjacent frames for the ambiguous HUST003 person singleton.",
        "",
        "## Decision",
        "",
        "- Remove only PTIT001 person ID 7662 at frame 653. Its box is on a fixed storefront sign/detail with no visible person.",
        "- Retain 19 tracks. Several are uncertain or have poor boxes, but the image shows an object or does not support a confident deletion.",
        "- HUST003 person ID 47748 is likely an ID fragment: an almost same-position person box continues under ID 47730 in adjacent frames.",
        "- PTIT002 bus ID 69 is a real bus with incomplete/oversized boxes; flag localization for later review, do not count it as a spurious object.",
        "- Tiny PTIT001/002 car candidates remain uncertain at this resolution; no destructive cleanup without stronger evidence.",
        "",
        "This is a risk-ranked sample, not a manual review of every 1–5-box track in the dataset.",
        "",
    ]
    NOTES.write_text("\n".join(notes), encoding="utf-8")
    print(json.dumps({"reviewed": len(reviewed), "false_positives": 1,
                      "outcomes": str(OUTCOMES), "notes": str(NOTES)}, indent=2))


if __name__ == "__main__":
    main()
