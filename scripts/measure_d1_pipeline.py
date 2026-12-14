"""Measure warmed A0 and D1 inference on identical CampusFlow samples."""
import argparse
import csv
import io
import json
import time

from pilot_d1_far_crops import (
    BATCH, CLASSES, DATA, FOCUS, OUT, PROJECT, VN, YOLO, active_regions,
    additions, crops, cv2, np, resolve_model_ids, roi_contains, sha256,
)
from datetime import datetime

ROOT = OUT / "d1_far_crop_all11" / "speed"
SAMPLES = 48


def status(message, done, total):
    stamp = datetime.now(VN).isoformat(timespec="seconds")
    target = ROOT / "SPEED_PROGRESS.md"
    temp = target.with_suffix(".tmp")
    temp.write_text(f"# Đo tốc độ A0 và D1\n\n{message} · {done}/{total} frame-lượt · {stamp}\n\n"
                    "[Log chạy](stdout.log) · [Log lỗi](stderr.log)\n", encoding="utf-8")
    temp.replace(target)


def run_batch(paths, model, mapping, video_roi, tiled, full_imgsz=960):
    images = [cv2.imdecode(np.fromfile(p,dtype="uint8"), cv2.IMREAD_COLOR) for p in paths]
    if any(image is None for image in images):
        raise ValueError("Failed to decode frame")
    opts = dict(imgsz=960, device=0, conf=.25, iou=.7, max_det=300, verbose=False)
    full = model.predict(images, classes=sorted(mapping), **dict(opts, imgsz=full_imgsz))
    names = {category: name for name, category in CLASSES.items()}
    tiles = [tile for image in images for tile in crops(image)] if tiled else []
    focus = [i for i, category in mapping.items() if names[category] in FOCUS]
    output = io.StringIO()
    extra = model.predict([t[-1] for t in tiles], classes=focus, **opts) if tiled else []
    for i, (path, result) in enumerate(zip(paths, full, strict=True)):
        frame = int(path.stem)
        regions = active_regions(video_roi, frame)
        boxes = []
        for x, y, u, v, conf, cls in result.boxes.data.cpu().tolist():
            category = mapping[int(cls)]
            box = dict(xyxy=[x,y,u,v], conf=conf, class_id=category)
            box["class"] = names[category]
            if roi_contains(box, regions):
                boxes.append(box)
        if tiled:
            span = slice(i*3,i*3+3)
            boxes.extend(additions(extra[span], tiles[span], mapping, regions, boxes))
        output.write(json.dumps(dict(frame_idx=frame, detections=boxes))+"\n")


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-resolutions", action="store_true")
    args = parser.parse_args()
    if args.compare_resolutions:
        ROOT = OUT / "micro_f1" / "campusflow_1280" / "paired_speed"
        ROOT.mkdir(parents=True, exist_ok=True)
    config = json.loads((OUT/"candidate_selection/campusflow_exploratory/a0.json").read_text())
    checkpoint = PROJECT / config["weights"]
    if sha256(checkpoint) != config["weights_sha256"]:
        raise ValueError("A0 checkpoint hash mismatch")
    lock = json.loads((OUT/"campusflow_test_lock.json").read_text())
    roi = json.loads((DATA/"roi_config.json").read_text(encoding="utf-8"))["videos"]
    model = YOLO(str(checkpoint))
    mapping = resolve_model_ids(model)
    total = len(lock["videos"])*SAMPLES*2
    done = 0
    status("Đang khởi động GPU",done,total)
    with (ROOT/"speed.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["video","lighting","method","frames","seconds","frames_per_second","ms_per_frame"])
        for index, v in enumerate(lock["videos"]):
            vid = v["video"]
            frames = sorted((DATA/"frames"/vid).glob("*.jpg"))
            if len(frames) != v["frames"]:
                raise ValueError(f"Frame count mismatch for {vid}")
            paths = [frames[(i+1)*len(frames)//(SAMPLES+1)] for i in range(SAMPLES)]
            methods = [("D1_960", True, 960), ("D1_1280", True, 1280)] if args.compare_resolutions else [
                ("A0", False, 960), ("D1", True, 960)]
            order = methods if index % 2 == 0 else list(reversed(methods))
            for method, tiled, full_imgsz in order:
                run_batch(paths[:BATCH], model, mapping, roi[vid], tiled, full_imgsz)
                start = time.perf_counter()
                for i in range(0,len(paths),BATCH):
                    run_batch(paths[i:i+BATCH], model, mapping, roi[vid], tiled, full_imgsz)
                seconds = time.perf_counter()-start
                writer.writerow([vid,v["lighting"],method,len(paths),seconds,len(paths)/seconds,1000*seconds/len(paths)])
                stream.flush()
                done += len(paths)
                status(f"Đang đo · đã xong {vid.upper()} {method}",done,total)
                print(vid, method, round(seconds,3), flush=True)
    status("Hoàn tất · xem speed.csv",done,total)


if __name__ == "__main__":
    main()
