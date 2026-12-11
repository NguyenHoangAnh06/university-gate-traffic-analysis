"""Prepare a compact visual audit of V257 long gaps with alternate IDs on the bridge.

This script reads only. It ranks candidate same-ID gaps, then overlays both the
resumed ID and the alternate ID on source-frame crops. It does not edit labels.
It is intentionally not run until the V257 audit and labels are ready.
"""
import json
import importlib.util
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
REPORT = ROOT / "gap_redetection_review" / "long_gap_reacquisition_all_classes_v257.json"
LABELS = ROOT / "botsort_by_class_60_repaired_v257"
OUT = ROOT / "gap_redetection_review" / "internal_gap_visual_review_v257_round35"
IMAGE_CACHE = OUT / "source_frames"
MAX_CASES = 20
# Visually screened from the first 50 non-prior trajectory candidates.
# This allowlist keeps pairs with plausible same-object continuity and drops
# obvious adjacent-person/object confusions found in the preliminary sheets.
# Exclude all reviewed pairs through round 21. R16/R17 use corrected manifests;
# the initial superseded selections are omitted. R22/R23 are added below because
# their visual batches duplicate one another. Applied remaps through V256 are added below.
EXCLUSION_INPUTS = [
    ("legacy_v99", "internal_gap_visual_review_v99/summary.json", "candidates", "old_id", "alternate_id", "class", "legacy"),
    ("legacy_v101_followup", "internal_gap_followup_v101/evidence.json", "cases", "old", "alt", "klass", "legacy"),
    ("archive_v111_round2", "internal_gap_visual_review_v111_round2/summary.json", "candidates", "old_id", "alternate_id", "class", "archive"),
    ("round01_v122", "internal_gap_visual_review_v122_round1/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round02_v125", "internal_gap_visual_review_v125_round2/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round03_v126", "internal_gap_visual_review_v126_round3/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round04_v127", "internal_gap_visual_review_v127_round4/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round05_v128", "internal_gap_visual_review_v128_round5/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round06_v129", "internal_gap_visual_review_v129_round6/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round07_v130", "internal_gap_visual_review_v130_round7/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round08_v131", "internal_gap_visual_review_v131_round8/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round09_v132", "internal_gap_visual_review_v132_round9/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round10_v133", "internal_gap_visual_review_v133_round10/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round11_v134", "internal_gap_visual_review_v134_round11/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round12_v136", "internal_gap_visual_review_v136_round12/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round13_v137", "internal_gap_visual_review_v137_round13/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round14_v138", "internal_gap_visual_review_v138_round14/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round15_v139", "internal_gap_visual_review_v139_round15/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round16_v140_corrected", "internal_gap_visual_review_v140_round16_corrected/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round17_v141_corrected", "internal_gap_visual_review_v141_round17_corrected/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round18_v142", "internal_gap_visual_review_v142_round18/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round19_v143", "internal_gap_visual_review_v143_round19/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round20_v144", "internal_gap_visual_review_v144_round20/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
    ("round21_v145", "internal_gap_visual_review_v145_round21/summary.json", "candidates", "old_id", "alternate_id", "class", "round"),
]

ADDITIONAL_REVIEW_SUMMARIES = [
    "internal_gap_visual_review_v173_round22/summary.json",
    "internal_gap_visual_review_v175_round23/summary.json",
    "internal_gap_visual_review_v223_round24/summary.json",
    "internal_gap_visual_review_v227_round25/summary.json",
    "internal_gap_visual_review_v228_round26/summary.json",
    "internal_gap_visual_review_v231_round27/summary.json",
    "internal_gap_visual_review_v232_round28/summary.json",
    "internal_gap_visual_review_v235_round29/summary.json",
    "internal_gap_visual_review_v237_round30/summary.json",
    "internal_gap_visual_review_v241_round31/summary.json",
    "internal_gap_visual_review_v245_round32/summary.json",
    "internal_gap_visual_review_v250_round33/summary.json",
    "internal_gap_visual_review_v253_round34/summary.json",
]

frame_renderer_path = Path(__file__).with_name("render_short_track_noise_review_v221_batch1.py")
frame_renderer_spec = importlib.util.spec_from_file_location("short_track_frame_renderer", frame_renderer_path)
frame_renderer = importlib.util.module_from_spec(frame_renderer_spec)
frame_renderer_spec.loader.exec_module(frame_renderer)
frame_renderer.SOURCE = LABELS
frame_renderer.OUT = OUT
frame_renderer.SOURCE_FRAMES = OUT / "source_frames"


def candidate_score(gap, alt):
    missing = gap["missing_frames"]
    hits = alt["hits"]
    if missing < 10 or hits < max(8, math.ceil(0.70 * missing)):
        return None
    distances = [float(x.get("center_distance_over_diag", x.get("center_distance_over_diagonal", 1.0)))
                 for x in alt.get("frames", [])]
    mean_distance = float(np.mean(distances)) if distances else 1.0
    coverage = min(1.0, hits / max(missing, 1))
    score = coverage * max(0.0, 1.0 - 0.30 * mean_distance)
    # Modestly favor multi-second intervals without discarding short occlusions.
    score *= 0.75 + 0.25 * min(1.0, missing / 30.0)
    return score, coverage, mean_distance


def make_pair_key(video, klass, old_id, alternate_id):
    return (str(video), str(klass), tuple(sorted((int(old_id), int(alternate_id)))))


def load_prior_exclusions():
    review_root = ROOT / "gap_redetection_review"
    source_sets = []
    key_sources = defaultdict(set)
    source_metadata = []
    for name, relative_path, container, old_key, alt_key, class_key, scope in EXCLUSION_INPUTS:
        path = review_root / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Required prior review manifest missing: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get(container)
        if not isinstance(rows, list):
            raise RuntimeError(f"Expected list field {container!r} in {path}")
        keys = set()
        for row in rows:
            key = make_pair_key(row["video"], row[class_key], row[old_key], row[alt_key])
            if key in keys:
                raise RuntimeError(f"Duplicate pair key within {name}: {key}")
            keys.add(key)
            key_sources[key].add(name)
        source_sets.append((name, scope, keys))
        source_metadata.append({
            "name": name,
            "path": str(path.relative_to(PROJECT)),
            "scope": scope,
            "candidate_keys": len(keys),
        })

    round_sets = [(name, keys) for name, scope, keys in source_sets if scope == "round"]
    archive_sets = [(name, keys) for name, scope, keys in source_sets if scope == "archive"]
    if len(round_sets) != 21:
        raise RuntimeError(f"Expected exactly 21 prior round manifests; found {len(round_sets)}")
    checked_sets = round_sets + archive_sets
    pairwise_intersections = []
    for i, (name_a, keys_a) in enumerate(checked_sets):
        for name_b, keys_b in checked_sets[i + 1:]:
            overlap = keys_a & keys_b
            if overlap:
                pairwise_intersections.append({
                    "source_a": name_a,
                    "source_b": name_b,
                    "overlap_count": len(overlap),
                    "keys": [key_to_json(key) for key in sorted(overlap)],
                })
    if pairwise_intersections:
        raise RuntimeError(f"Prior R1ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Å“R19/archive manifests overlap: {pairwise_intersections[:2]}")

    # V99 and its V101 follow-up may contain repeated historical
    # pairs. Keep the union, and record that legacy overlap in the manifest.
    legacy_sets = [(name, keys) for name, scope, keys in source_sets if scope == "legacy"]
    legacy_overlaps = []
    for i, (name_a, keys_a) in enumerate(legacy_sets):
        for name_b, keys_b in legacy_sets[i + 1:]:
            overlap = keys_a & keys_b
            if overlap:
                legacy_overlaps.append({
                    "source_a": name_a,
                    "source_b": name_b,
                    "overlap_count": len(overlap),
                    "keys": [key_to_json(key) for key in sorted(overlap)],
                })

    all_keys = set().union(*(keys for _, _, keys in source_sets))

    # Include every bridge/remap decision through V256, even if a decision
    # was made outside one of the visual-batch manifests. These keys may
    # intentionally overlap visual reviews; record rather than reject that.
    decision_keys = set()
    decision_metadata = []
    for path in sorted(review_root.glob("gap_bridge_decision_v*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        target_version = int(payload.get("target_version", payload.get("target_label_version", 0)))
        if not (125 <= target_version <= 256):
            continue
        rows = payload.get("reviewed_bridges", payload.get("applied_remaps", []))
        if not isinstance(rows, list):
            raise RuntimeError(f"Expected reviewed_bridges list in {path}")
        keys = set()
        for row in rows:
            old_ids = row.get("from_track_ids")
            if old_ids is None:
                old_ids = [row.get("from_track_id", row.get("from_id", row.get("old_id")))]
            alt_id = row.get("to_track_id", row.get("to_id", row.get("alternate_id")))
            if not old_ids or any(old_id is None for old_id in old_ids) or alt_id is None or row.get("video") is None or row.get("class") is None:
                raise RuntimeError(f"Cannot form decision exclusion key from {path}: {row}")
            for old_id in old_ids:
                keys.add(make_pair_key(row["video"], row["class"], old_id, alt_id))
        decision_keys.update(keys)
        for key in keys:
            key_sources[key].add(path.name)
        decision_metadata.append({"name": path.name, "target_version": target_version,
                                  "candidate_keys": len(keys)})
    all_keys |= decision_keys

    # V173/R22 and V175/R23 share 20 keys; R24-R34 are disjoint. Exclude all thirteen summaries.
    extra_sets = {}
    for relative in ADDITIONAL_REVIEW_SUMMARIES:
        path = review_root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Required prior review summary missing: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("candidates")
        if not isinstance(rows, list):
            raise RuntimeError(f"Expected candidates list in {path}")
        keys = {
            make_pair_key(row["video"], row["class"], row["old_id"], row["alternate_id"])
            for row in rows
        }
        if len(keys) != len(rows):
            raise RuntimeError(f"Duplicate pair keys in prior summary {path}")
        extra_sets[relative] = keys
    if len(extra_sets) != 13:
        raise RuntimeError("Expected reviewed summaries for rounds 22 through 34")
    r22 = extra_sets["internal_gap_visual_review_v173_round22/summary.json"]
    r23 = extra_sets["internal_gap_visual_review_v175_round23/summary.json"]
    r24 = extra_sets["internal_gap_visual_review_v223_round24/summary.json"]
    r25 = extra_sets["internal_gap_visual_review_v227_round25/summary.json"]
    r26 = extra_sets["internal_gap_visual_review_v228_round26/summary.json"]
    r27 = extra_sets["internal_gap_visual_review_v231_round27/summary.json"]
    r28 = extra_sets["internal_gap_visual_review_v232_round28/summary.json"]
    r29 = extra_sets["internal_gap_visual_review_v235_round29/summary.json"]
    r30 = extra_sets["internal_gap_visual_review_v237_round30/summary.json"]
    r31 = extra_sets["internal_gap_visual_review_v241_round31/summary.json"]
    r32 = extra_sets["internal_gap_visual_review_v245_round32/summary.json"]
    r33 = extra_sets["internal_gap_visual_review_v250_round33/summary.json"]
    r34 = extra_sets["internal_gap_visual_review_v253_round34/summary.json"]
    if (len(r22 & r23) != 20 or (r22 | r23) & r24 or (r22 | r23 | r24) & r25
            or (r22 | r23 | r24 | r25) & r26 or (r22 | r23 | r24 | r25 | r26) & r27
            or (r22 | r23 | r24 | r25 | r26 | r27) & r28
            or (r22 | r23 | r24 | r25 | r26 | r27 | r28) & r29
            or (r22 | r23 | r24 | r25 | r26 | r27 | r28 | r29) & r30
            or (r22 | r23 | r24 | r25 | r26 | r27 | r28 | r29 | r30) & r31
            or (r22 | r23 | r24 | r25 | r26 | r27 | r28 | r29 | r30 | r31) & r32
            or (r22 | r23 | r24 | r25 | r26 | r27 | r28 | r29 | r30 | r31 | r32) & r33
            or (r22 | r23 | r24 | r25 | r26 | r27 | r28 | r29 | r30 | r31 | r32 | r33) & r34):
        raise RuntimeError("Expected R22/R23 to share 20 pairs; R24-R34 must be disjoint")
    extra_keys = set.union(*extra_sets.values())
    extra_overlap_with_prior = len(extra_keys & all_keys)
    for key in extra_keys:
        for relative in extra_sets:
            if key in extra_sets[relative]:
                key_sources[key].add(relative)
    all_keys |= extra_keys
    exact_manifest = [
        {**key_to_json(key), "source_manifests": sorted(key_sources[key])}
        for key in sorted(all_keys)
    ]
    metadata = {
        "inputs": source_metadata,
        "prior_raw_key_count": sum(len(keys) for _, _, keys in source_sets),
        "prior_unique_key_count": len(all_keys),
        "prior_duplicate_key_count_across_inputs": sum(len(keys) for _, _, keys in source_sets) - len(all_keys),
        "round_manifest_count": len(round_sets),
        "round_pairwise_overlap_count": 0,
        "archive_round_pairwise_overlap_count": 0,
        "legacy_overlaps": legacy_overlaps,
        "applied_decision_inputs_through_v256": decision_metadata,
        "applied_decision_unique_keys": len(decision_keys),
        "decision_keys_already_in_review_manifests": len(decision_keys & set().union(*(keys for _, _, keys in source_sets))),
        "additional_review_summaries": ADDITIONAL_REVIEW_SUMMARIES,
        "round22_round23_same_pair_union_count": len(r22 | r23),
        "round26_pair_count": len(r26),
        "round27_pair_count": len(r27),
        "round28_pair_count": len(r28),
        "round33_pair_count": len(r33),
        "round34_pair_count": len(r34),
        "additional_reviewed_pairs_unique": len(extra_keys),
        "additional_reviewed_pair_overlap_with_previous_inputs": extra_overlap_with_prior,
        "exact_exclusion_keys": exact_manifest,
    }
    return all_keys, metadata


def key_to_json(key):
    return {"video": key[0], "class": key[1], "pair_ids": list(key[2])}


def select_candidates(report):
    ranked = []
    for video, data in report["videos"].items():
        for gap in data.get("same_id_long_gaps", []):
            for alt in gap.get("same_class_alternative_ids_inside_bridge", []):
                ranking = candidate_score(gap, alt)
                if ranking is None:
                    continue
                score, coverage, mean_distance = ranking
                ranked.append({
                    "video": video,
                    "class": gap["class"],
                    "old_id": gap["track_id"],
                    "alternate_id": alt["track_id"],
                    "left_frame": gap["left_frame"],
                    "right_frame": gap["right_frame"],
                    "gap_frames": gap["missing_frames"],
                    "gap_seconds": gap["seconds_at_10fps"],
                    "hits": alt["hits"],
                    "coverage": round(coverage, 4),
                    "mean_center_distance_over_diag": round(mean_distance, 4),
                    "rank_score": round(score, 4),
                    "alt_frames": alt["frames"],
                    "endpoint_boxes": gap["endpoint_boxes"],
                })
    ranked.sort(key=lambda x: (x["rank_score"], x["hits"], x["gap_frames"]), reverse=True)

    excluded, exclusion_metadata = load_prior_exclusions()
    after_exclusion = [row for row in ranked if make_pair_key(
        row["video"], row["class"], row["old_id"], row["alternate_id"]) not in excluded]

    # First take one pair per video/class. If fewer than 20 categories are
    # available, fill in a second pass capped at two pairs per video/class.
    selected, selected_keys, category_counts = [], set(), defaultdict(int)
    for row in after_exclusion:
        category = (row["video"], row["class"])
        key = make_pair_key(row["video"], row["class"], row["old_id"], row["alternate_id"])
        if category_counts[category] or key in selected_keys:
            continue
        selected.append(row)
        selected_keys.add(key)
        category_counts[category] += 1
        if len(selected) == MAX_CASES:
            break
    if len(selected) < MAX_CASES:
        for row in after_exclusion:
            category = (row["video"], row["class"])
            key = make_pair_key(row["video"], row["class"], row["old_id"], row["alternate_id"])
            if category_counts[category] >= 2 or key in selected_keys:
                continue
            selected.append(row)
            selected_keys.add(key)
            category_counts[category] += 1
            if len(selected) == MAX_CASES:
                break
    if len(selected_keys) != len(selected) or selected_keys & excluded:
        raise RuntimeError("Selected cases overlap each other or a prior exclusion key")
    return ranked, after_exclusion, selected, exclusion_metadata


def chosen_frames(case):
    alts = case["alt_frames"]
    mid = len(alts) // 2
    picks = [alts[0]["frame"], alts[mid]["frame"], alts[-1]["frame"]]
    # Keep first, middle, and last alternate-ID observations; endpoints anchor
    # the same ID before and after the occlusion/dropout.
    values = [case["left_frame"], *picks, case["right_frame"]]
    return list(dict.fromkeys(values))


def load_records(cases):
    needed = defaultdict(set)
    for case in cases:
        needed[case["video"]].update(chosen_frames(case))
    records = defaultdict(dict)
    for video, indices in needed.items():
        with (LABELS / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for frame_i, line in enumerate(stream):
                if frame_i in indices:
                    records[video][frame_i] = json.loads(line)
                if frame_i > max(indices):
                    break
    return records


def fetch_image(video, frame):
    IMAGE_CACHE.mkdir(parents=True, exist_ok=True)
    target = IMAGE_CACHE / f"{video}_f{frame:04d}.jpg"
    if not target.is_file():
        raise FileNotFoundError(f"Source frame was not extracted: {target}")
    image = cv2.imread(str(target))
    if image is None:
        raise RuntimeError(f"Could not decode {target}")
    return image


def find_box(record, track_id):
    for row in record["detections"]:
        if row.get("track_id") == track_id:
            return row["xyxy"]
    return None


def panel(image, case, frame, record, width=300, height=190):
    old_box = find_box(record, case["old_id"])
    alt_box = find_box(record, case["alternate_id"])
    active = alt_box if alt_box is not None else old_box
    if active is None:
        active = case["endpoint_boxes"][0]
    x1, y1, x2, y2 = active
    pad = max(55, int(max(x2 - x1, y2 - y1) * 1.6))
    h, w = image.shape[:2]
    xa, ya = max(0, int(x1 - pad)), max(0, int(y1 - pad))
    xb, yb = min(w, int(x2 + pad)), min(h, int(y2 + pad))
    crop = image[ya:yb, xa:xb].copy()
    if old_box:
        a, b, c, d = [round(q) for q in old_box]
        cv2.rectangle(crop, (a - xa, b - ya), (c - xa, d - ya), (30, 230, 30), 2)
    if alt_box:
        a, b, c, d = [round(q) for q in alt_box]
        cv2.rectangle(crop, (a - xa, b - ya), (c - xa, d - ya), (0, 165, 255), 2)
    if crop.size == 0:
        crop = np.zeros((height, width, 3), dtype=np.uint8)
    crop = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
    if frame == case["left_frame"]:
        state = f"old ID {case['old_id']} before gap"
    elif frame == case["right_frame"]:
        state = f"old ID {case['old_id']} after gap"
    else:
        state = f"alt ID {case['alternate_id']} in gap"
    text = f"f{frame}  {state}"
    cv2.putText(crop, text, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(crop, text, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 255, 255), 1, cv2.LINE_AA)
    return crop


def render(cases, records):
    OUT.mkdir(parents=True, exist_ok=True)
    all_frames = sorted({(c["video"], f) for c in cases for f in chosen_frames(c)})
    images = {}
    # Small bounded concurrency keeps the local FFmpeg/CUDA still endpoint stable.
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pair: pool.submit(fetch_image, *pair) for pair in all_frames}
        for pair, future in futures.items():
            images[pair] = future.result()
    for page_start in range(0, len(cases), 4):
        rows = []
        for case in cases[page_start:page_start + 4]:
            frames = chosen_frames(case)
            row = []
            for frame in frames:
                record = records[case["video"]][frame]
                row.append(panel(images[(case["video"], frame)], case, frame, record))
            while len(row) < 5:
                row.append(np.zeros_like(row[0]))
            title = (f"{case['video']} {case['class']} | old {case['old_id']} -> alt {case['alternate_id']} | "
                     f"gap {case['gap_seconds']}s | bridge hits {case['hits']}/{case['gap_frames']} | "
                     f"mean offset {case['mean_center_distance_over_diag']:.2f} diag")
            title_strip = np.zeros((26, 1500, 3), dtype=np.uint8)
            cv2.putText(title_strip, title, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        (241, 241, 241), 1, cv2.LINE_AA)
            rows.append(np.vstack([title_strip, np.hstack(row)]))
        page = np.vstack(rows)
        cv2.imwrite(str(OUT / f"page_{page_start // 4 + 1:02d}.jpg"), page)


def main():
    if not REPORT.is_file():
        raise FileNotFoundError(f"V257 audit report is not ready; expected {REPORT}")
    if not LABELS.is_dir():
        raise FileNotFoundError(f"V257 labels are not ready; expected {LABELS}")
    integrity = json.loads((LABELS / "integrity_audit.json").read_text(encoding="utf-8"))
    if integrity.get("status") != "passed" or integrity.get("version") != 257:
        raise AssertionError("V257 label integrity must pass before rendering gap review")
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    ranked, after_exclusion, selected, exclusion_metadata = select_candidates(report)
    if len(selected) != MAX_CASES:
        raise RuntimeError(f"Expected {MAX_CASES} selected cases; got {len(selected)}")
    OUT.mkdir(parents=True, exist_ok=False)
    IMAGE_CACHE.mkdir(parents=True, exist_ok=True)
    frame_tracks = [{"video": case["video"], "frames": chosen_frames(case)} for case in selected]
    frame_renderer.extract_frames(frame_tracks, frame_renderer.load_manifest())
    records = load_records(selected)
    render(selected, records)
    manifest = {
        "version": 257,
        "round": 35,
        "report_input": str(REPORT.relative_to(PROJECT)),
        **exclusion_metadata,
    }
    (OUT / "prior_exclusion_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    selected_keys = [make_pair_key(row["video"], row["class"], row["old_id"], row["alternate_id"])
                     for row in selected]
    summary = {
        "version": 257,
        "round": 35,
        "report_input": str(REPORT.relative_to(PROJECT)),
        "labels_source": str(LABELS.relative_to(PROJECT)),
        "candidate_total_before_exclusion": len(ranked),
        "candidate_total_after_exclusion": len(after_exclusion),
        "visual_candidates": len(selected),
        "selection_rule": "Rank persistent same-ID gap candidates by alternate-ID bridge coverage and geometric continuity; exclude prior visual pairs from rounds 1-34, legacy/archive reviews, and applied bridge decisions through V256; consolidate the duplicate V173/V175 batches; diversify the highest-ranked cases across video/class. These are visual review candidates only.",
        "overlay_legend": {"green": "same ID before/after the gap", "orange": "alternate ID detected within the gap"},
        "candidates": [{k: v for k, v in row.items() if k != "alt_frames"} for row in selected],
        "prior_exclusion_inputs": exclusion_metadata["inputs"],
        "prior_exclusion_key_count_raw": exclusion_metadata["prior_raw_key_count"],
        "prior_exclusion_key_count_unique": exclusion_metadata["prior_unique_key_count"],
        "prior_exclusion_manifest": "prior_exclusion_manifest.json",
        "pairwise_overlap_checks": {
            "R1_R21_and_archive_overlap_count": 0,
            "round22_round23_same_pair_union_count": exclusion_metadata["round22_round23_same_pair_union_count"],
            "round26_pair_count": exclusion_metadata["round26_pair_count"],
            "additional_round22_26_overlap_with_older_inputs": exclusion_metadata["additional_reviewed_pair_overlap_with_previous_inputs"],
            "selected_internal_overlap_count": len(selected) - len(set(selected_keys)),
            "selected_vs_prior_overlap_count": 0,
            "legacy_V99_V101_overlaps_documented": exclusion_metadata["legacy_overlaps"],
        },
        "interpretation": "Candidate-only. Visual screening raises plausible same-object cases for deeper frame-by-frame review; crowded overlap and long gaps can still hide ID switches. No labels were changed.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    notes = [
        "# V257 Round 35 internal-gap review",
        "",
        f"The V257 report contains {len(ranked):,} high-persistence candidates before prior-case exclusion and {len(after_exclusion):,} after exclusion. This review renders the top {len(selected)} cases by trajectory score, diversified across video/class.",
        "Each row shows the same ID before and after the dropout, and three frames where an alternate ID was detected within the predicted bridge.",
        "Green marks the original ID; orange marks the alternate ID. A repeated alternate ID on the bridge does not prove identity: it may be another person or vehicle crossing nearby. Trajectory score is a ranking aid; inspect visual appearance and local traffic context before proposing any identity change.",
        f"Exact prior exclusion keys are recorded in `prior_exclusion_manifest.json` ({exclusion_metadata['prior_unique_key_count']} unique keys). R1-R21 and V111 archive are checked for overlap; V99/V101 legacy overlap is documented and deduplicated. The V173/R22 and V175/R23 summaries contain the same 20 pairs; their union is excluded once, together with the disjoint R24-R34 batches. Applied bridge decision keys through V256 are also excluded.",
        "No annotations were changed. Use the sheets only to decide which candidates merit frame-by-frame identity review.",
        "",
        "## Files",
        "",
        "- `summary.json`: selected candidates, input versions, and overlap checks.",
        "- `prior_exclusion_manifest.json`: exact prior keys, source manifests, and overlap audit.",
        "- `page_01.jpg` through `page_05.jpg`: source-frame contact sheets.",
        "- `source_frames/`: still images extracted by the local source-frame endpoint.",
    ]
    (OUT / "review_notes.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
    print(json.dumps({
        "ranked_before_exclusion": len(ranked),
        "ranked_after_exclusion": len(after_exclusion),
        "prior_unique_keys": exclusion_metadata["prior_unique_key_count"],
        "selected": len(selected),
        "output": str(OUT),
        "exclusion_manifest": str(OUT / "prior_exclusion_manifest.json"),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()


