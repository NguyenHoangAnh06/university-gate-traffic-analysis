"""Screen fixed far-road crops against cached YOLO26m on a paired frame sample."""
import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from itertools import islice

import cv2
import numpy as np
from ultralytics import YOLO

from assemble_final_data_v268 import active_regions, roi_contains
from inventory_campusflow_test import DATA, OUT, PROJECT
from predict_frozen_campusflow import CLASSES, resolve_model_ids, sha256, supplemental_nms
from score_frozen_campusflow import accumulate, row_from_counts

ROOT = OUT / "d1_far_crop_pilot"
VIDEOS = ("neu_001", "neu_002")
SAMPLES = 96
TOTAL = SAMPLES * len(VIDEOS)
DONE = 0
BATCH = 4
FOCUS = {"person", "motorcycle"}
VN = timezone(timedelta(hours=7))


def progress(stage, done, state="Đang chạy"):
    global DONE
    DONE = done
    now = datetime.now(VN).strftime("%d/%m/%Y %H:%M:%S")
    content = (
        f"# D1 · Thử crop vùng đường xa\n\n"
        f"**{state}** · {now} (Việt Nam)\n\n"
        f"{stage} · **{done}/{TOTAL} frame**.\n\n"
        "[Log chạy](stdout.log) · [Log lỗi](stderr.log)\n"
    )
    target = ROOT / "D1_PROGRESS.md"
    temp = target.with_suffix(".tmp")
    temp.write_text(content, encoding="utf-8")
    for attempt in range(5):
        try:
            temp.replace(target)
            break
        except PermissionError as error:
            if attempt == 4:
                print(f"Progress log update skipped: {error}", flush=True)
            else:
                time.sleep(.2 * (attempt + 1))
    print(stage, done, flush=True)


def crops(image, band=(.25, .63), horizontal_overlap=.25, horizontal_span=(0., 1.)):
    height, width = image.shape[:2]
    top, bottom = round(height * band[0]), round(height * band[1])
    tile_width = 1 / (3 - 2 * horizontal_overlap)
    step = (1 - tile_width) / 2
    origin, end = horizontal_span
    for index in range(3):
        left, right = index * step, index * step + tile_width
        x1 = round(width * (origin + (end-origin) * left))
        x2 = round(width * (origin + (end-origin) * right))
        yield x1, top, x2, bottom, image[top:bottom, x1:x2]


def intersect_over_union(a, b):
    x, y, u, v = a
    p, q, r, s = b
    intersection = max(0, min(u, r) - max(x, p)) * max(0, min(v, s) - max(y, q))
    return intersection / ((u-x)*(v-y) + (r-p)*(s-q) - intersection)


def additions(results, tiles, mapping, roi, base, *, before_merge=None, max_crop_area=96**2,
              filter_crop_edges=True, crop_audit=None):
    candidates = defaultdict(list)
    names = {i: name for name, i in CLASSES.items()}
    for tile, (result, (left, top, right, bottom, _)) in enumerate(zip(results, tiles, strict=True)):
        for x, y, u, v, conf, cls in result.boxes.data.cpu().tolist():
            cid = mapping[int(cls)]
            x, y, u, v = x+left, y+top, u+left, v+top
            box = dict(xyxy=[x,y,u,v], conf=conf, class_id=cid)
            box["class"] = names[cid]
            reason = "kept"
            if x >= u or y >= v:
                reason = "invalid"
            elif (u-x)*(v-y) > max_crop_area:
                reason = "area"
            elif filter_crop_edges and (y <= top+2 or v >= bottom-2 or (left and x <= left+2)
                                        or (right < tiles[-1][2] and u >= right-2)):
                reason = "edge"
            elif not roi_contains(box, roi):
                reason = "roi"
            if crop_audit is not None:
                distances = [y - top, bottom - v]
                if left:
                    distances.append(x - left)
                if right < tiles[-1][2]:
                    distances.append(right - u)
                crop_audit.append(dict(box, tile=tile, filter=reason, crop_margin=min(distances)))
            if reason == "kept":
                candidates[cid].append(box)
    if before_merge is not None:
        before_merge.extend(box for boxes in candidates.values() for box in boxes)
    new = []
    for cid, boxes in candidates.items():
        anchors = [d for d in base if d["class_id"] == cid]
        unmatched = [d for d in boxes if all(
            intersect_over_union(d["xyxy"], a["xyxy"]) < .45 for a in anchors
        )]
        new.extend(supplemental_nms(unmatched, .45))
    return new


def main():
    global ROOT, TOTAL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Score every frame in the locked benchmark.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.full:
        ROOT = OUT / "d1_far_crop_all11"
    if args.output_dir:
        ROOT = args.output_dir
        ROOT.mkdir(parents=True, exist_ok=False)
    config_path = args.config or OUT / "candidate_selection/campusflow_exploratory/a0.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    checkpoint = PROJECT / config["weights"]
    if sha256(checkpoint) != config["weights_sha256"]:
        raise ValueError("A0 checkpoint hash mismatch")
    lock = json.loads((OUT / "campusflow_test_lock.json").read_text())
    sizes = {v["video"]: v["frames"] for v in lock["videos"]}
    videos = tuple(sizes) if args.full else VIDEOS
    TOTAL = sum(sizes.values()) if args.full else SAMPLES * len(VIDEOS)
    progress("Đang nạp mô hình", 0)
    roi = json.loads((DATA / "roi_config.json").read_text(encoding="utf-8"))["videos"]
    model = YOLO(str(checkpoint))
    mapping = resolve_model_ids(model)
    kwargs = dict(imgsz=960, device=0, conf=.25, iou=.70, max_det=300, verbose=False)
    focus_ids = [i for i, cid in mapping.items() if cid in {CLASSES[c] for c in FOCUS}]
    counts = defaultdict(Counter)
    timings = []
    done = 0
    base_root = args.base_dir or OUT / "campusflow_final_predictions" / config["run_id"]
    for vid in videos:
        selected = range(sizes[vid]) if args.full else {i * (sizes[vid]-1) // (SAMPLES-1) for i in range(SAMPLES)}
        crop_seconds = 0.0
        inference_seconds = 0.0
        processed = 0
        with (DATA/"labels/roi"/f"{vid}.jsonl").open(encoding="utf-8") as refs, \
                (base_root/f"{vid}.jsonl").open(encoding="utf-8") as preds, \
                (ROOT/f"{vid}.jsonl").open("w", encoding="utf-8") as output:
            rows = ((a,b) for i,(a,b) in enumerate(zip(refs,preds,strict=True)) if i in selected)
            for chunk in iter(lambda:list(islice(rows,BATCH)), []):
                samples = []
                for a,b in chunk:
                    ref, baseline = json.loads(a), json.loads(b)
                    frame = ref["frame_idx"]
                    if frame != baseline["frame_idx"]:
                        raise ValueError(f"Frame mismatch {vid}/{frame}")
                    image_path = DATA/"frames"/vid/f"{frame:06d}.jpg"
                    image = cv2.imdecode(np.fromfile(image_path,dtype="uint8"),cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError(f"Cannot decode {image_path}")
                    samples.append((ref,baseline,list(crops(image))))
                tiles = [tile for _,_,group in samples for tile in group]
                start = time.perf_counter()
                results = model.predict([tile[-1] for tile in tiles], classes=focus_ids, **kwargs)
                inference_seconds += time.perf_counter()-start
                for index,(ref,baseline,group) in enumerate(samples):
                    frame = ref["frame_idx"]
                    base = baseline["operating_detections"]
                    new = additions(results[index*3:index*3+3],group, mapping,active_regions(roi[vid],frame),base)
                    for name in CLASSES:
                        truth = [d for d in ref["detections"] if d["class"] == name]
                        previous = [d for d in base if d["class"] == name]
                        added = [d for d in new if d["class"] == name]
                        accumulate(truth,previous,counts[vid,"A0",name])
                        accumulate(truth,previous+added,counts[vid,"D1",name])
                    output.write(json.dumps(dict(frame_idx=frame, added=new))+"\n")
                crop_seconds += time.perf_counter()-start
                done += len(samples)
                processed += len(samples)
                if processed % 40 == 0 or processed == len(selected):
                    progress(f"Đã detect và chấm {vid.upper()} ({processed}/{len(selected)})", done)
        if processed != len(selected):
            raise ValueError(f"Unexpected frame count for {vid}: {processed}")
        timings.append(dict(video=vid,frames=processed,inference_seconds=inference_seconds,
                            incremental_seconds=crop_seconds))
        (ROOT/"timing.json").write_text(json.dumps(timings,indent=2),encoding="utf-8")
    if done != TOTAL:
        raise ValueError(f"Unexpected frame count: {done}")
    rows = [dict(method=method, **row_from_counts(vid,name,total))
            for (vid,method,name),total in sorted(counts.items())]
    with (ROOT/"metrics.csv").open("w",encoding="utf-8-sig",newline="") as output:
        writer = csv.DictWriter(output,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (ROOT/"timing.json").write_text(json.dumps(timings,indent=2),encoding="utf-8")
    progress("Đã xuất metrics.csv và timing.json",done,"Hoàn tất")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        progress("Xem chi tiết trong log lỗi",DONE,"Dừng do lỗi")
        raise
