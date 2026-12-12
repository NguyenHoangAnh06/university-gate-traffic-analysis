"""Run genuine YOLO detection and classwise BoT-SORT on an uploaded video."""
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from benchmark_tracking import CLASSES, replay, split

WEIGHTS = Path(__file__).resolve().parents[2]
COCO = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def analyze(video, output, device, progress):
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError("Không đọc được video đã chuẩn hóa")
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        size = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        progress("Đang tải YOLO26", 0, total)
        model = YOLO(str(WEIGHTS / ("yolo26m.pt" if device == "cpu" else "yolo26x.pt")))
        frames = []
        while True:
            batch = []
            for _ in range(4):
                ok, image = capture.read()
                if not ok:
                    break
                batch.append(image)
            if not batch:
                break
            predictions = model.predict(batch, device=device, imgsz=640 if device == "cpu" else 1536,
                                        conf=.10, iou=.55, classes=list(COCO), max_det=300, verbose=False)
            for result in predictions:
                frames.append(split([
                    {"class": COCO[int(category)], "xyxy": [x, y, u, v], "conf": confidence}
                    for x, y, u, v, confidence, category in result.boxes.data.cpu().tolist()
                ]))
            progress("Đang phát hiện đối tượng", len(frames), total or None)
    finally:
        capture.release()
    if not frames or (total and len(frames) != total):
        raise ValueError("Video không có đủ frame giải mã")
    progress("Đang gán ID bằng BoT-SORT", len(frames), len(frames))
    tracked = replay("botsort", frames, size)
    with output.open("x", encoding="utf-8") as stream:
        for i in range(len(frames)):
            row = {"frame_idx": i, "detections": [box for cls in CLASSES for box in tracked[cls][i]]}
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
