"""Run one fixed COCO detector over the locked VisDrone MOT frame sequences."""
import argparse
import json
import zipfile
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from ultralytics import YOLO

from benchmark_tracking import digest, write


COCO = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
PREDICT = {"imgsz": 960, "conf": .1, "iou": .55, "max_det": 600, "device": 0,
           "half": True, "classes": list(COCO), "verbose": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "inventory", "weights", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = json.loads(args.inventory.read_bytes())
    lock = {"archive_sha256": digest(args.archive), "inventory_sha256": digest(args.inventory),
            "weights_sha256": digest(args.weights), "predict": PREDICT, "batch": 4}
    config = args.output / "inputs.lock.json"
    if config.exists() and json.loads(config.read_bytes()) != lock:
        raise ValueError("Detection cache inputs changed")
    write(config, lock)
    model = YOLO(args.weights)
    with zipfile.ZipFile(args.archive) as archive:
        for index, clip in enumerate(source["clips"], 1):
            sequence = clip["sequence"]
            target = args.output / f"{sequence}.jsonl"
            if target.exists():
                print(f"{index}/7 {sequence} already cached", flush=True)
                continue
            images = sorted(name for name in archive.namelist()
                            if PurePosixPath(name).parent.name == sequence and name.lower().endswith(".jpg"))
            if len(images) != clip["frames"] or [int(PurePosixPath(name).stem) for name in images] != list(range(1, len(images) + 1)):
                raise ValueError(f"Unexpected numbered frames in {sequence}")
            temp = target.with_suffix(".partial")
            with temp.open("w", encoding="utf-8") as stream:
                for offset in range(0, len(images), lock["batch"]):
                    batch = [cv2.imdecode(np.frombuffer(archive.read(name), dtype=np.uint8), cv2.IMREAD_COLOR)
                             for name in images[offset:offset + lock["batch"]]]
                    if any(image is None for image in batch):
                        raise ValueError(f"Undecodable image in {sequence}/{offset}")
                    for frame, result in enumerate(model.predict(batch, **PREDICT), offset):
                        boxes = [
                            {"class": COCO[int(category)], "xyxy": [x1, y1, x2, y2], "conf": confidence}
                            for x1, y1, x2, y2, confidence, category in result.boxes.data.cpu().tolist()
                        ]
                        height, width = result.orig_shape
                        stream.write(json.dumps({"frame_idx": frame, "width": width, "height": height,
                                                 "detections": boxes}, separators=(",", ":")) + "\n")
            temp.replace(target)
            print(f"{index}/7 {sequence}: {len(images)} frames", flush=True)


if __name__ == "__main__":
    main()
