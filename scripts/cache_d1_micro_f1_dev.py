"""Cache external-camera D1 predictions for confidence calibration."""
import argparse
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path

import pilot_d1_far_crops as pilot
from score_d1_bdd_dark import DEV, stream
from score_d1_rlivit_dev import ROOT, SOURCE_FIVE

REPORT = pilot.OUT / "micro_f1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-imgsz", type=int, choices=(960, 1280, 1536, 1600), default=960)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--batch", type=int, default=pilot.BATCH)
    parser.add_argument("--gamma", type=float, choices=(.7, .85, 1.), default=1.)
    parser.add_argument("--clahe", action="store_true")
    parser.add_argument("--capture-filter-audit", action="store_true")
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--profile", action="store_true", help="Record elapsed seconds by inference stage.")
    parser.add_argument("--limit-per-camera", type=int)
    parser.add_argument("--crop-overlap", type=float, choices=(.20, .25, .35), default=.25)
    parser.add_argument("--crop-windows", type=Path,
                        help="JSON mapping camera group to normalized x1,y1,x2,y2 tile windows.")
    parser.add_argument("--no-crop-area-cap", action="store_true")
    parser.add_argument("--no-crop-edge-filter", action="store_true")
    parser.add_argument("--extra-band", action="store_true")
    parser.add_argument("--bdd-dark", action="store_true")
    parser.add_argument("--yolov8", action="store_true")
    parser.add_argument("--more-cameras", action="store_true")
    args = parser.parse_args()
    if args.more_cameras and args.bdd_dark:
        parser.error("Select one external data source")
    if args.extra_band and args.full_imgsz != 1280:
        parser.error("--extra-band requires --full-imgsz 1280")
    output_dir = REPORT if args.full_imgsz == 960 else REPORT / "full1280"
    if args.extra_band:
        output_dir = REPORT / "full1280_extra_band"
    if args.yolov8:
        output_dir = output_dir / "yolov8m"
    if args.bdd_dark:
        output_dir = output_dir / "bdd_dark"
    if args.more_cameras:
        output_dir = output_dir / "rlivit_more_cameras"
    if args.batch < 1:
        parser.error("--batch must be positive")
    if args.limit_per_camera is not None and args.limit_per_camera < 1:
        parser.error("--limit-per-camera must be positive")
    if args.checkpoint and args.yolov8:
        parser.error("Select one checkpoint")
    if args.clahe and args.gamma != 1:
        parser.error("Run CLAHE and gamma as separate variants")
    if args.crop_windows and args.extra_band:
        parser.error("Select either camera crop windows or the extra band")
    experimental = (args.full_imgsz >= 1536 or args.no_crop_area_cap or args.no_crop_edge_filter or args.clahe
                    or args.checkpoint is not None or args.gamma != 1 or args.crop_overlap != .25
                    or args.half or args.limit_per_camera is not None or args.crop_windows is not None
                    or args.profile)
    if experimental and args.output_dir is None:
        parser.error("Experimental settings require --output-dir")
    if args.output_dir is not None:
        output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    pilot.ROOT = output_dir
    pilot.BATCH = args.batch
    source = Path(json.loads((ROOT / "materialized.json").read_text())["dataset"]).parent
    groups = {group: (source / f"dev_{group}.txt").read_text().splitlines()
              for group in ("day", "night")}
    label_dir = source / "labels" / "dev"
    if args.bdd_dark:
        groups = {"night": [str(DEV / path) for path in (DEV / "val_dark.txt").read_text().splitlines()]}
        label_dir = DEV / "labels" / "val"
    dataset_name = "BDD Dark" if args.bdd_dark else "R-LiViT"
    if args.more_cameras:
        data = REPORT / "rlivit_more_cameras"
        groups = {}
        with (data / "manifest.csv").open(encoding="utf8") as source_manifest:
            for row in csv.DictReader(source_manifest):
                groups.setdefault("location_" + row["location"], []).append(row["image"])
        if {key: len(paths) for key, paths in groups.items()} != {"location_3": 192, "location_7": 372}:
            raise ValueError("Unexpected external camera manifest")
        label_dir = data / "labels"
        dataset_name = "R-LiViT locations 3 and 7"
    windows = {}
    if args.crop_windows:
        windows = json.loads(args.crop_windows.read_text(encoding="utf-8-sig"))
        if set(windows) != set(groups):
            parser.error("Crop windows must cover every selected camera group")
        for window in windows.values():
            left, top, right, bottom = window
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                parser.error("Crop windows must have valid normalized bounds")
    if args.limit_per_camera is not None:
        groups = {group: paths[:args.limit_per_camera] for group, paths in groups.items()}
    pilot.TOTAL = sum(map(len, groups.values()))
    pilot.progress(f"Đọc checkpoint và danh sách dev {dataset_name}", 0)
    config = json.loads((pilot.OUT / "campusflow_final_predictions/a0_960_exploratory/frozen_config.json").read_text())
    checkpoint = pilot.PROJECT / config["weights"]
    if pilot.sha256(checkpoint) != config["weights_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    if args.yolov8:
        checkpoint = Path(os.environ["LOCALAPPDATA"]) / "CampusFlowMOT" / "checkpoints" / "yolov8m.pt"
    if args.checkpoint:
        checkpoint = args.checkpoint.resolve(strict=True)
    print(f"Checkpoint {checkpoint.name}: {pilot.sha256(checkpoint)}", flush=True)
    model = pilot.YOLO(str(checkpoint))
    selected = {cid: model.names[cid] for cid in pilot.resolve_model_ids(model)}
    pending = output_dir / "rlivit_d1.jsonl.part"
    done = 0
    timings = Counter() if args.profile else None
    cache_started = time.perf_counter()
    try:
        with pending.open("w", encoding="utf-8") as output:
            for group, paths in groups.items():
                results = stream(model, paths, selected, True, on_batch=lambda _: None, capture_before_merge=True,
                                 full_imgsz=args.full_imgsz, extra_band=args.extra_band,
                                 max_crop_area=float("inf") if args.no_crop_area_cap else 96**2,
                                 gamma=args.gamma, filter_crop_edges=not args.no_crop_edge_filter,
                                 horizontal_overlap=args.crop_overlap, clahe=args.clahe,
                                 capture_filter_audit=args.capture_filter_audit, half=args.half,
                                 crop_window=windows.get(group), timings=timings)
                for path, result in zip(paths, results, strict=True):
                    write_started = time.perf_counter()
                    frame = Path(path).stem
                    if Path(result.path).stem != frame:
                        raise ValueError(f"Unexpected frame for {path}")
                    height, width = result.orig_shape
                    truth = []
                    for line in (label_dir / f"{frame}.txt").read_text().splitlines():
                        category, x, y, w, h = map(float, line.split())
                        truth.append(dict(
                            label=SOURCE_FIVE[int(category)],
                            xyxy=[(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height],
                        ))
                    preds = [dict(label=selected[int(cid)], conf=conf, xyxy=[x, y, u, v])
                             for x, y, u, v, conf, cid in result.boxes.data.tolist()]
                    record = dict(frame=frame, group=group, shape=[height, width], truth=truth, predictions=preds,
                                  before_merge=result.before_merge)
                    if args.capture_filter_audit:
                        record["filter_audit"] = result.filter_audit
                    output.write(json.dumps(record) + "\n")
                    if timings is not None:
                        timings["labels_and_output"] += time.perf_counter() - write_started
                    done += 1
                    if done % 20 == 0:
                        pilot.progress(f"Xuất cache dev {dataset_name} · {group}", done)
        pending.replace(output_dir / "rlivit_d1.jsonl")
        if timings is not None:
            elapsed = time.perf_counter() - cache_started
            (output_dir / "timing.json").write_text(json.dumps(dict(
                frames=done, elapsed_seconds=elapsed, frames_per_second=done/elapsed,
                seconds_by_stage=dict(timings),
            ), indent=2), encoding="utf-8")
        pilot.progress(f"Đã xuất cache D1 trên dev {dataset_name}", done, "Hoàn tất")
    except Exception:
        pilot.progress("Xem stderr.log", done, "Dừng do lỗi")
        raise


if __name__ == "__main__":
    main()
