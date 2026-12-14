"""Evaluate the frozen 1280 D1 candidate on the locked CampusFlow benchmark."""
import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import pilot_d1_far_crops as pilot

REPORT = pilot.OUT / "micro_f1" / "campusflow_1280"


def main():
    global REPORT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--full-imgsz", type=int, choices=(1280, 1536), default=1280)
    parser.add_argument("--batch", type=int, default=pilot.BATCH)
    parser.add_argument("--resume", action="store_true", help="Reuse complete clip predictions in the selected run.")
    parser.add_argument("--final-nms-iou", type=float)
    parser.add_argument("--source-confidence", type=float, nargs=2, metavar=("FULL", "CROP"))
    parser.add_argument("--v2-context", action="store_true",
                        help="Verify weak full-image boxes with crop evidence and protect bus/truck confidence.")
    parser.add_argument("--truck-confidence", type=float,
                        help="Override the V2 confidence floor for truck detections.")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    if args.final_nms_iou is not None and not 0 < args.final_nms_iou <= 1:
        parser.error("--final-nms-iou must be in (0, 1]")
    if args.source_confidence and any(not .001 <= value <= 1 for value in args.source_confidence):
        parser.error("--source-confidence values must be between 0.001 and 1")
    if args.v2_context and (args.source_confidence != [.10, .50] or args.final_nms_iou != .55
                            or args.full_imgsz != 1536):
        parser.error("--v2-context requires the frozen YOLO26x full/crop configuration")
    if args.truck_confidence is not None and (
        not args.v2_context or not .25 <= args.truck_confidence <= 1
    ):
        parser.error("--truck-confidence requires --v2-context and a floor in [.25, 1]")
    if args.resume:
        if args.output_dir is None or not (args.output_dir / "frozen_config.json").is_file():
            parser.error("--resume requires an existing --output-dir with a frozen configuration")
        REPORT = args.output_dir
    elif args.checkpoint or args.full_imgsz != 1280 or args.output_dir or args.final_nms_iou is not None or args.source_confidence:
        if args.output_dir is None or args.output_dir.exists():
            parser.error("Experimental runs require a new output directory")
        REPORT = args.output_dir
        REPORT.mkdir(parents=True)
    pilot.ROOT = REPORT
    lock_path = pilot.OUT / "campusflow_test_lock.json"
    videos = json.loads(lock_path.read_text())["videos"]
    pilot.TOTAL = sum(video["frames"] for video in videos)
    done = 0
    pilot.progress("Loading locked test", done)
    try:
        if args.checkpoint:
            checkpoint = args.checkpoint.resolve(strict=True)
            weights_sha256 = pilot.sha256(checkpoint)
        else:
            config = json.loads((pilot.OUT / "campusflow_final_predictions/a0_960_exploratory/frozen_config.json").read_text())
            checkpoint = pilot.PROJECT / config["weights"]
            weights_sha256 = pilot.sha256(checkpoint)
            if weights_sha256 != config["weights_sha256"]:
                raise ValueError("Checkpoint hash mismatch")
        roi_path = pilot.DATA / "roi_config.json"
        roi = json.loads(roi_path.read_text(encoding="utf-8"))["videos"]
        frozen = dict(full_imgsz=args.full_imgsz, crop_imgsz=960, band=[.25, .63], confidence=.25,
                      match_iou=.50, merge_iou=.45, weights_sha256=weights_sha256,
                      test_lock_sha256=pilot.sha256(lock_path), roi_sha256=pilot.sha256(roi_path))
        frozen["batch"] = args.batch
        if args.final_nms_iou is not None:
            frozen["final_nms_iou"] = args.final_nms_iou
        full_confidence, crop_confidence = args.source_confidence or (.25, .25)
        if args.source_confidence:
            frozen["source_confidence"] = {"full": full_confidence, "crop": crop_confidence}
        if args.v2_context:
            frozen["v2_context"] = dict(
                weak_full_max=.15, crop_support_min=.08, support_iou=.50,
                tile_margin=16, full_area_cap=96**2, vehicle_confidence=.25,
                support_classes=["person", "motorcycle"], protected_classes=["bus", "truck"])
        if args.truck_confidence is not None:
            frozen["v2_context"]["truck_confidence"] = args.truck_confidence
        config_path = REPORT / "frozen_config.json"
        previous = {}
        if args.resume:
            recorded = json.loads(config_path.read_text(encoding="utf-8"))
            recorded.setdefault("batch", pilot.BATCH)
            if recorded != frozen:
                raise ValueError("Resume configuration differs from the frozen configuration")
            summaries_path = REPORT / "per_video.json"
            if summaries_path.is_file():
                previous = {row["video"]: row for row in json.loads(summaries_path.read_text(encoding="utf-8"))}
        else:
            config_path.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
        model = pilot.YOLO(str(checkpoint))
        mapping = pilot.resolve_model_ids(model)
        names = {cid: name for name, cid in pilot.CLASSES.items()}
        focus_ids = sorted(cid for cid, label in mapping.items() if names[label] in pilot.FOCUS)
        options = dict(device=0, iou=.70, max_det=300, verbose=False)
        totals = defaultdict(Counter)
        summaries = []
        for video in videos:
            name = video["video"]
            refs = pilot.DATA / "labels" / "roi" / f"{name}.jsonl"
            if pilot.sha256(refs) != video["label_sha256"]:
                raise ValueError(f"Reference hash mismatch: {name}")
            frames = pilot.DATA / "frames" / name
            start = time.perf_counter()
            count = 0
            completed = REPORT / f"{name}.jsonl"
            if args.resume and completed.is_file():
                count = rescore_completed_clip(refs, completed, video, totals)
                done += count
                elapsed = previous.get(name, {}).get("seconds")
                summaries.append(clip_summary(video, count, elapsed, totals))
                pilot.progress(f"CampusFlow {name}: verified saved clip", done)
                continue
            partial = REPORT / f"{name}.part"
            with refs.open(encoding="utf-8") as input_file, partial.open("w", encoding="utf-8") as output:
                for batch in iter(lambda: list(pilot.islice(input_file, args.batch)), []):
                    records = list(map(json.loads, batch))
                    paths = [frames / f"{r['frame_idx']:06d}.jpg" for r in records]
                    images = [pilot.cv2.imdecode(pilot.np.fromfile(path, dtype="uint8"),
                                                pilot.cv2.IMREAD_COLOR) for path in paths]
                    full = model.predict(images, imgsz=args.full_imgsz, classes=sorted(mapping), conf=.001, **options)
                    tiles = [tile for image in images for tile in pilot.crops(image)]
                    crops = model.predict([tile[-1] for tile in tiles], imgsz=960,
                                         classes=focus_ids, conf=min(.25, crop_confidence), **options)
                    support_crops = model.predict(
                        [tile[-1] for tile in tiles], imgsz=960, classes=focus_ids, conf=.07999, **options
                    ) if args.v2_context else None
                    for j, (ref, result) in enumerate(zip(records, full, strict=True)):
                        index = ref["frame_idx"]
                        if index != count:
                            raise ValueError(f"Frame index mismatch: {name}/{index}")
                        regions = pilot.active_regions(roi[name], index)
                        base = []
                        for x, y, u, v, conf, raw_label in result.boxes.data.cpu().tolist():
                            cid = mapping[int(raw_label)]
                            box = dict(xyxy=[round(z, 3) for z in (x, y, u, v)],
                                       conf=round(conf, 6), class_id=cid, **{"class": names[cid]})
                            if box["conf"] >= min(.25, full_confidence) and pilot.roi_contains(box, regions):
                                base.append(box)
                        span = slice(j * 3, j * 3 + 3)
                        anchors = [box for box in base if box["conf"] >= .25]
                        supplemental = pilot.additions(crops[span], tiles[span], mapping, regions, anchors)
                        proposals = ([box for box in base if box["conf"] >= full_confidence]
                                     + [box for box in supplemental if box["conf"] >= crop_confidence])
                        if args.final_nms_iou is not None:
                            proposals = suppress_by_class(proposals, args.final_nms_iou)
                        if support_crops is not None:
                            evidence = []
                            pilot.additions(support_crops[span], tiles[span], mapping, [], [],
                                            before_merge=evidence)
                            proposals = verify_v2_context(proposals, base, evidence, tiles[span])
                            if args.truck_confidence is not None:
                                proposals = filter_truck_confidence(proposals, args.truck_confidence)
                        for label in pilot.CLASSES:
                            truth = [box for box in ref["detections"] if box["class"] == label]
                            preds = [box for box in proposals if box["class"] == label]
                            pilot.accumulate(truth, preds, totals[name, label])
                        output.write(json.dumps(dict(frame_idx=index, detections=proposals)) + "\n")
                        count += 1
                        done += 1
                    if count % 40 == 0 or count == video["frames"]:
                        pilot.progress(f"CampusFlow {args.full_imgsz} · {name} · {count}/{video['frames']}", done)
            if count != video["frames"]:
                raise ValueError(f"Incomplete clip: {name}")
            partial.replace(completed)
            elapsed = time.perf_counter() - start
            summaries.append(clip_summary(video, count, elapsed, totals))
            write_summaries(summaries)
        write_summaries(summaries)
        merged = {}
        for group in ("all", "day", "dark"):
            counts = Counter()
            for video in videos:
                if group == "all" or video["lighting"] == group:
                    for label in pilot.CLASSES:
                        counts.update(totals[video["video"], label])
            merged[group] = pilot.row_from_counts(group, "all", counts)
        (REPORT / "results.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
        pilot.progress(f"CampusFlow {args.full_imgsz} complete", done, "Complete")
    except Exception:
        pilot.progress("See stderr.log", done, "Failed")
        raise


def write_summaries(summaries):
    pending = REPORT / "per_video.json.tmp"
    pending.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    pending.replace(REPORT / "per_video.json")


def clip_summary(video, count, elapsed, totals):
    name = video["video"]
    counts = Counter()
    classes = []
    for label in pilot.CLASSES:
        counts.update(totals[name, label])
        classes.append(pilot.row_from_counts(name, label, totals[name, label]))
    return dict(video=name, lighting=video["lighting"], frames=count, seconds=elapsed,
                metrics=pilot.row_from_counts(name, "all", counts), per_class=classes)


def rescore_completed_clip(refs, completed, video, totals):
    name = video["video"]
    count = 0
    with refs.open(encoding="utf-8") as reference, completed.open(encoding="utf-8") as predictions:
        for ref_line, pred_line in zip(reference, predictions, strict=True):
            ref, pred = json.loads(ref_line), json.loads(pred_line)
            if ref["frame_idx"] != count or pred["frame_idx"] != count:
                raise ValueError(f"Saved frame index mismatch: {name}/{count}")
            for label in pilot.CLASSES:
                truth = [box for box in ref["detections"] if box["class"] == label]
                proposals = [box for box in pred["detections"] if box["class"] == label]
                pilot.accumulate(truth, proposals, totals[name, label])
            count += 1
    if count != video["frames"]:
        raise ValueError(f"Incomplete saved clip: {name}")
    return count


def suppress_by_class(proposals, threshold):
    kept = defaultdict(list)
    for box in sorted(proposals, key=lambda item: -item["conf"]):
        peers = kept[box["class"]]
        if all(pilot.intersect_over_union(other["xyxy"], box["xyxy"]) < threshold for other in peers):
            peers.append(box)
    return [box for peers in kept.values() for box in peers]


def filter_truck_confidence(proposals, floor):
    return [box for box in proposals if box["class"] != "truck" or box["conf"] >= floor]


def verify_v2_context(proposals, full, evidence, tiles):
    full_keys = {(b["class_id"], tuple(b["xyxy"]), b["conf"]) for b in full}
    kept = []
    for box in proposals:
        name = box["class"]
        if name in {"bus", "truck"} and box["conf"] < .25:
            continue
        x, y, u, v = box["xyxy"]
        if (name in {"person", "motorcycle"} and box["conf"] < .15
                and (box["class_id"], tuple(box["xyxy"]), box["conf"]) in full_keys
                and (u-x)*(v-y) <= 96**2
                and any(x >= l+16 and y >= t+16 and u <= r-16 and v <= b-16
                        for l, t, r, b, _ in tiles)
                and not any(peer["class"] == name and peer["conf"] >= .08
                            and pilot.intersect_over_union(peer["xyxy"], box["xyxy"]) >= .50
                            for peer in evidence)):
            continue
        kept.append(box)
    return kept


if __name__ == "__main__":
    main()

