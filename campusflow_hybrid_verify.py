"""Produce per-frame boxes from a fixed COCO/M05 class mapping and rescore them."""

import argparse
from hashlib import file_digest
from itertools import product
import json
import time
import zipfile

import numpy as np

import campusflow_coco_refine as coco
from campusflow_coco_refined_baseline import EVAL_IOUS, NMS, load_predictions
from campusflow_hybrid_car_boxes import OUT
from campusflow_m04_ablation import ARCHIVE, CLASSES, manifest_and_rois, saved
from campusflow_m04_ablation_score import label_arrays, match_classes, overlaps_xyxy
from campusflow_m05_frame_predictions import CHUNK
from campusflow_m05_gap_refinement import bridge
from campusflow_m05_refinement_strict_check import local_rule
from campusflow_m05_score_tiles import (baseline_boxes, fused_boxes, read_full_frame, read_tiles, select_additions)
from campusflow_m05_tile_verification import covered, keep_verified
from campusflow_m05_truck_tracks import LABELS, select_frame_boxes, video_data
from campusflow_m05_truck_votes import VoteTracker, candidates, evidence
from campusflow_relabel_eval import class_and_micro
from kaggle_baselines.runtime import write_json


CLASS_SOURCES = dict(zip(CLASSES, ("coco", "m05", "m05", "coco", "m05"), strict=True))
COUNTS = ("TP", "FP", "FN")


def source_configs():
    coco_summary = coco.report("summary")
    m05 = json.loads((coco.M05_OUT / "summary.json").read_text())
    patch = json.loads(LABELS.with_name("ket_qua_cham_lai.json").read_text())
    with LABELS.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == patch["patched_labels_sha256"]
    assert coco_summary["labels_sha256"] == m05["labels_sha256"] == patch["patched_labels_sha256"]
    assert coco_summary["frames"] == m05["frames"] == patch["frames"]
    assert m05["checkpoint_sha256"] == patch["checkpoint_sha256"]
    assert coco_summary["best"] == "tiles_gap"
    signature = json.dumps({"labels_sha256": patch["patched_labels_sha256"],
                            "coco_checkpoint": coco_summary["checkpoint_sha256"],
                            "m05_checkpoint": m05["checkpoint_sha256"], "class_sources": CLASS_SOURCES,
                            "coco_tile_stages": [coco_summary["coco"][key]["settings"]
                                                 for key in ("tiles_add", "tiles_verify", "tiles_gap")],
                            "coco_whole": coco_summary["coco"]["temporal"]["settings"],
                            "m05_whole": m05["whole_frame_settings"],
                            "m05_temporal": m05["whole_frame_temporal_settings"],
                            "m05_refined": m05["new_max_micro"]["settings"]}, sort_keys=True)
    return coco_summary, m05, patch, signature


def refined_boxes(frame, whole, tiles, roi, width, height, rules):
    initial, tile_rule, verify_rule, gap_rule = rules
    base, base_scores = baseline_boxes(frame, whole, roi, initial, with_scores=True)
    boxes, scores = tiles[frame]
    tile_evidence = overlaps_xyxy(boxes[scores >= verify_rule[2]], base).max(axis=0, initial=0.)
    keep = keep_verified(verify_rule, base_scores, base[:, 3] - base[:, 1], covered(base, roi, width, height), tile_evidence)
    base = fused_boxes(base[keep], frame, whole, tiles, tile_rule)
    coords, confidence, votes = bridge(frame, whole, roi)
    additions = select_additions(gap_rule, confidence, coords[:, 3] - coords[:, 1], votes,
                                 overlaps_xyxy(coords, base).max(axis=1, initial=0.), overlaps_xyxy(coords, coords))
    return np.concatenate((base, coords[additions]))


def labeled_boxes(boxes, cid):
    return np.column_stack((boxes, np.full(len(boxes), cid)))


def save_frame_boxes(path, frames, rows, signature):
    partial = path.with_suffix(".part")
    with partial.open("wb") as stream:
        np.savez_compressed(stream, frames=frames, rows=np.concatenate(rows),
                            offsets=np.r_[0, np.cumsum([len(r) for r in rows])], signature=signature)
    partial.replace(path)


def load_frame_boxes(path, frames):
    with np.load(path, allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache["frames"], frames)
        rows, offsets, signature = cache["rows"], cache["offsets"], cache["signature"].item()
    assert len(offsets) == len(frames) + 1 and offsets[0] == 0 and offsets[-1] == len(rows)
    return rows, offsets, signature


def prepare(archive, annotations, manifest, rois, coco_summary, m05, patch, signature):
    directory = OUT / "components"
    directory.mkdir(parents=True, exist_ok=True)
    whole = coco_summary["coco"]["temporal"]["settings"]
    coco_rules = tuple(np.asarray(rule) for rule in (whole["pedestrian_rule"],
                       *(coco_summary["coco"][key]["settings"][0] for key in ("tiles_add", "tiles_verify", "tiles_gap"))))
    m05_best = m05["new_max_micro"]["settings"]
    motorcycle = m05_best["motorcycle"]
    m05_rules = tuple(np.asarray(rule) for rule in (local_rule(m05["whole_frame_temporal_settings"]["motorcycle"])[0],
                      motorcycle["tile_fusion"], motorcycle["verification"], motorcycle["parameters"]))
    policies, descriptors = candidates()
    truck_rule = policies[descriptors.index(m05_best["truck"])]
    bus_nms = NMS.tolist().index(whole["bus"]["nms"])
    bus_conf = np.float32(whole["bus"]["confidence"])
    start = time.perf_counter()
    for v in sorted(manifest["videos_included"]):
        length = manifest["per_video"][v]["frames"]
        frames = np.arange(length)
        target = directory / f"{v}.npz"
        if target.exists():
            assert load_frame_boxes(target, frames)[2] == signature
            continue
        rows, offsets = load_predictions(v, length, coco_summary["checkpoint_sha256"])
        coco_whole = coco.observations(rows, offsets, whole)[0]
        coco_tiles = coco.read_tiles(v, frames, "full", coco.report("baseline"))[0]
        m05_whole = read_full_frame(v, length, patch)[1]
        m05_tiles = read_tiles("full", v, frames, patch)[1]
        features, truck_offsets, _, _, _, truck_boxes, track_ids, anchors, local = video_data(
            v, length, archive, annotations, rois, patch, tracker=VoteTracker(), evidence=evidence,
            return_local_evidence=True)
        active = np.empty(int(np.diff(truck_offsets).max()), dtype=np.int64)
        outputs = []
        with annotations.open(f"labels/roi/{v}.jsonl") as lines:
            for i, line in enumerate(lines):
                label = json.loads(line)
                assert label["frame_idx"] == i and label["video_id"] == v
                width, height, roi = label["width"], label["height"], rois[v](i)
                person = refined_boxes(i, coco_whole, coco_tiles, roi, width, height, coco_rules)
                moto = refined_boxes(i, m05_whole, m05_tiles, roi, width, height, m05_rules)
                a, b = offsets[i, bus_nms:bus_nms + 2]
                current = rows[a:b]
                bus = current[(current[:, 5] == 3) & (current[:, 4] >= bus_conf), :4].astype(np.float64)
                bus = bus[saved.in_roi(bus, roi)]
                lo, hi = truck_offsets[i:i + 2]
                count = select_frame_boxes(truck_rule, features, truck_boxes, track_ids, anchors, lo, hi, active, local)
                trucks = truck_boxes[active[:count]]
                outputs.append(np.concatenate([labeled_boxes(x, cid) for cid, x in ((0, person), (1, moto), (3, bus), (4, trucks))]))
        assert len(outputs) == length
        save_frame_boxes(target, frames, outputs, signature)
        print(f"{v}: four class streams materialized | {time.perf_counter() - start:.1f}s", flush=True)


def read_cars(video, length, patch, m05):
    expected = {"checkpoint_sha256": patch["checkpoint_sha256"], "labels_sha256": patch["patched_labels_sha256"],
                "original_labels_sha256": patch["original_labels_sha256"], "settings": m05["whole_frame_settings"]}
    for lo in range(0, length, CHUNK):
        hi = min(lo + CHUNK, length)
        path = OUT / "m05_car" / f"{video}_{lo:06d}.npz"
        rows, offsets, signature = load_frame_boxes(path, np.arange(lo, hi))
        assert json.loads(signature) == expected
        for a, b in zip(offsets[:-1], offsets[1:], strict=True):
            yield rows[a:b]


def validate_routing(coco_profile, m05_profile):
    def unpack(profile):
        return [[profile["by_class"][name][key] for key in COUNTS] for name in CLASSES]

    counts = {v: np.array([unpack(record["0.25"]), unpack(m05_profile["by_video_iou_025"][v])])
              for v, record in coco_profile["by_video"].items()}
    groups = sorted({v.split("_")[0] for v in counts})
    combinations = tuple(product(range(2), repeat=len(CLASSES)))
    by_group, test_counts = {}, []
    for group in groups:
        calibration = np.sum([values for v, values in counts.items() if not v.startswith(group + "_")], axis=0)
        test = np.sum([values for v, values in counts.items() if v.startswith(group + "_")], axis=0)
        winner = max(combinations, key=lambda route: class_and_micro(calibration[route, np.arange(len(CLASSES))])["f1"])
        selected = test[winner, np.arange(len(CLASSES))]
        test_counts.append(selected)
        by_group[group] = {"class_sources": {name: ("coco", "m05")[j] for name, j in zip(CLASSES, winner, strict=True)},
                           "hybrid_micro_f1": class_and_micro(selected)["f1"], "coco_micro_f1": class_and_micro(test[0])["f1"]}
    return {"scope": "Class routing alone excludes the held campus. The source thresholds were tuned previously on the full test.",
            "by_group": by_group, "overall": class_and_micro(np.sum(test_counts, axis=0))}


def verify(annotations, manifest, rois, coco_summary, m05, patch, signature, video_limit):
    directory = OUT / "predictions"
    directory.mkdir(parents=True, exist_ok=True)
    data = {}
    maximum = 0
    frames_checked = 0
    coco_profile = coco_summary["coco"][coco_summary["best"]]
    m05_profile = m05["new_max_micro"]
    start = time.perf_counter()
    videos = sorted(manifest["videos_included"])
    for v in videos[:video_limit]:
        length = manifest["per_video"][v]["frames"]
        frames = np.arange(length)
        parts, offsets, part_signature = load_frame_boxes(OUT / "components" / f"{v}.npz", frames)
        assert part_signature == signature
        cars = read_cars(v, length, patch, m05)
        outputs = []
        with annotations.open(f"labels/roi/{v}.jsonl") as lines:
            for frame, (line, car) in enumerate(zip(lines, cars, strict=True)):
                label = json.loads(line)
                assert label["frame_idx"] == frame and label["video_id"] == v
                boxes = np.concatenate((parts[offsets[frame]:offsets[frame + 1]], labeled_boxes(car, 2)))
                assert np.isfinite(boxes).all() and saved.in_roi(boxes[:, :4], rois[v](frame)).all()
                outputs.append(boxes)
        assert len(outputs) == length
        target = directory / f"{v}.npz"
        save_frame_boxes(target, frames, outputs, signature)

        # Read and score the merged prediction artifact independently of its reconstruction.
        predictions, positions, stored_signature = load_frame_boxes(target, frames)
        assert stored_signature == signature
        counts = np.zeros((len(EVAL_IOUS), len(CLASSES), 3), dtype=np.int64)
        with annotations.open(f"labels/roi/{v}.jsonl") as lines:
            for idx, line in enumerate(lines):
                truth, truth_class, _ = label_arrays(json.loads(line))
                rows = predictions[positions[idx]:positions[idx + 1]]
                pred_class = rows[:, 4].astype(np.int64)
                matched = match_classes(overlaps_xyxy(rows[:, :4], truth), pred_class, truth_class, EVAL_IOUS)
                n_pred = np.bincount(pred_class, minlength=len(CLASSES))
                n_truth = np.bincount(truth_class, minlength=len(CLASSES))
                for step, status in enumerate(matched):
                    tp = np.bincount(pred_class[status >= 0], minlength=len(CLASSES))
                    counts[step] += np.column_stack((tp, n_pred - tp, n_truth - tp))
        for i, name in enumerate(CLASSES):
            historical = (coco_profile["by_video"][v]["0.25"] if CLASS_SOURCES[name] == "coco"
                          else m05_profile["by_video_iou_025"][v])
            np.testing.assert_array_equal(counts[0, i], [historical["by_class"][name][k] for k in COUNTS],
                                          err_msg=f"{v} {name}")
        data[v] = counts
        frames_checked += length
        maximum = max(maximum, int(np.diff(positions).max()))
        print(f"{v}: {length} merged frames scored | {time.perf_counter() - start:.1f}s", flush=True)
    total = np.sum(list(data.values()), axis=0)
    if video_limit is None:
        assert len(data) == 11 and frames_checked == patch["frames"]
        for step, iou in enumerate(EVAL_IOUS):
            for cid, name in enumerate(CLASSES):
                source = coco_profile["by_iou"] if CLASS_SOURCES[name] == "coco" else m05_profile["by_evaluation_iou"]
                expected = [source[str(iou)]["by_class"][name][k] for k in COUNTS]
                np.testing.assert_array_equal(total[step, cid], expected, err_msg=f"{name} at {iou}")
    result = {"class_sources": CLASS_SOURCES, "frames": frames_checked, "videos": len(data),
              "maximum_predictions_per_frame": maximum, "signature": json.loads(signature),
              "predictions": {"directory": "predictions", "columns": ["x1", "y1", "x2", "y2", "class_id"],
                              "class_order": list(CLASSES), "order": "Original scoring priority is preserved within each class."},
              "by_iou": {str(iou): class_and_micro(total[step]) for step, iou in enumerate(EVAL_IOUS)},
              "by_video": {v: {str(iou): class_and_micro(counts[i]) for i, iou in enumerate(EVAL_IOUS)}
                           for v, counts in data.items()}}
    if video_limit is None:
        result["routing_holdout_025"] = validate_routing(coco_profile, m05_profile)
    write_json(OUT / ("summary.json" if video_limit is None else "pilot.json"), result)
    print({key: value["f1"] for key, value in result["by_iou"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "verify"))
    parser.add_argument("--video-limit", type=int)
    args = parser.parse_args()
    coco_summary, m05, patch, signature = source_configs()
    with zipfile.ZipFile(ARCHIVE) as archive, zipfile.ZipFile(LABELS) as annotations:
        manifest, rois = manifest_and_rois(archive)
        if args.phase == "prepare":
            prepare(archive, annotations, manifest, rois, coco_summary, m05, patch, signature)
        else:
            verify(annotations, manifest, rois, coco_summary, m05, patch, signature, args.video_limit)


if __name__ == "__main__":
    main()
