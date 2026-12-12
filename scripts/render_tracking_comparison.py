"""Render synchronized tracker overlays using an identical detector cache."""
import argparse
from itertools import zip_longest
from pathlib import Path

import cv2
import numpy as np

from report_tracking_benchmark import load


def render(images, left, right, start, count, output):
    left_rows, right_rows = load(left), load(right)
    stop = min(start + count, len(left_rows))
    if not 0 <= start < stop:
        raise ValueError("Requested range contains no frames")
    if len(left_rows) != len(right_rows):
        raise ValueError("Tracker frame counts differ")
    width, height = 960, 540
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 10, (2 * width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open output {output}")
    try:
        for index in range(start, stop):
            rows = left_rows[index], right_rows[index]
            if any(row["frame_idx"] != index for row in rows):
                raise ValueError(f"Frame index mismatch at {index}")
            image = cv2.imdecode(np.fromfile(images / f"{index:06d}.jpg", dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot decode frame {index}")
            sx, sy = width / image.shape[1], height / image.shape[0]
            canvas = cv2.resize(image, (width, height))
            for a, b in zip_longest(*(row["detections"] for row in rows)):
                if a is None or b is None or any(a[k] != b[k] for k in ("xyxy", "class", "conf")):
                    raise ValueError(f"Detector boxes differ at frame {index}")
            panels = []
            for source, row in zip((left, right), rows, strict=True):
                panel = canvas.copy()
                for box in row["detections"]:
                    track = box["track_id"]
                    x1, y1, x2, y2 = (round(coord * scale) for coord, scale in zip(box["xyxy"], (sx, sy, sx, sy)))
                    color = tuple(80 + abs(track) * k % 175 for k in (37, 73, 113)) if box["assigned"] else (160, 160, 160)
                    cv2.rectangle(panel, (x1, y1), (x2, y2), color, 1)
                    cv2.putText(panel, str(track) if box["assigned"] else "?", (x1, max(10, y1 - 2)),
                                cv2.FONT_HERSHEY_SIMPLEX, .35, color, 1)
                cv2.rectangle(panel, (0, 0), (width, 30), (20, 20, 20), -1)
                cv2.putText(panel, f"{source.parent.name} | {source.stem} | frame {index}",
                            (12, 21), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
                panels.append(panel)
            writer.write(np.hstack(panels))
    finally:
        writer.release()
    return stop - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    print(f"{render(args.images, args.left, args.right, args.start, args.count, args.output)} frames")


if __name__ == "__main__":
    main()
