#!/usr/bin/env python3
"""Render saved per-frame YOLO proposals over the original V268 frames."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2


PROJECT = Path(__file__).resolve().parents[1]
DATASET = PROJECT / "data" / "final_v268_truck_bus_reviewed_25"
PREDICTIONS = PROJECT / "predictions" / "default_yolo_v8_v11_v26_m_20261207"
OUTPUT_ROOT = PROJECT / "reports" / "default_yolo_v8_v11_v26_m_20261207" / "visualizations"
CLASS_COLORS = {
    "person": (60, 220, 70),
    "motorcycle": (0, 165, 255),
    "bicycle": (255, 230, 0),
    "car": (50, 70, 245),
    "bus": (220, 60, 220),
    "truck": (0, 210, 255),
}


def draw_detection(frame, detection: dict) -> None:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = detection["xyxy"]
    x1 = max(0, min(width - 1, int(round(x1))))
    y1 = max(0, min(height - 1, int(round(y1))))
    x2 = max(0, min(width - 1, int(round(x2))))
    y2 = max(0, min(height - 1, int(round(y2))))
    color = CLASS_COLORS.get(detection["class"], (255, 255, 255))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    label = f"{detection['class']} {float(detection['conf']):.2f}"
    (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    top = max(0, y1 - text_height - baseline - 4)
    cv2.rectangle(frame, (x1, top), (min(width - 1, x1 + text_width + 6), y1), color, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 3, max(text_height, y1 - baseline - 2)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (10, 10, 10),
        1,
        cv2.LINE_AA,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default="neu_001", help="Video ID, e.g. neu_001")
    parser.add_argument("--model", default="yolov8m", help="Model folder under the prediction run")
    parser.add_argument("--conf", type=float, default=0.25, help="Minimum displayed confidence")
    parser.add_argument("--fps", type=float, default=10.0, help="Rendered playback frame rate")
    parser.add_argument("--crf", type=int, default=22, help="H.264 quality; lower is larger/better")
    args = parser.parse_args()
    if not 0.0 <= args.conf <= 1.0 or args.fps <= 0 or not 0 <= args.crf <= 51:
        parser.error("conf must be 0..1, fps > 0, and crf 0..51")

    frame_dir = DATASET / "frames" / args.video
    prediction_path = PREDICTIONS / args.model / f"{args.video}.jsonl"
    frame_paths = sorted(frame_dir.glob("*.jpg"))
    if not frame_paths or not prediction_path.is_file():
        raise FileNotFoundError(f"Missing frames or predictions for {args.model}/{args.video}")

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg was not found on PATH")
    first_frame = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if first_frame is None:
        raise RuntimeError(f"Could not decode {frame_paths[0]}")
    height, width = first_frame.shape[:2]

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_ROOT / f"{args.model}_{args.video}_conf{int(args.conf * 100):02d}.mp4"
    preview = output.with_name(output.stem + "_frame000000.jpg")
    metadata_path = output.with_suffix(".json")
    partial = output.with_name(output.stem + ".partial.mp4")
    log_path = output.with_suffix(".ffmpeg.log")
    if output.exists() or preview.exists() or metadata_path.exists() or partial.exists():
        raise FileExistsError(f"Refusing to overwrite an existing visualization: {output}")

    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{width}x{height}",
        "-framerate", str(args.fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "fast", "-crf", str(args.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(partial),
    ]

    frame_count = box_count = 0
    first_preview_saved = False
    with prediction_path.open(encoding="utf-8") as predictions, log_path.open("wb") as ffmpeg_log:
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=ffmpeg_log)
        try:
            for frame_path in frame_paths:
                line = predictions.readline()
                if not line:
                    raise RuntimeError(f"Prediction JSONL ended before {frame_path.name}")
                record = json.loads(line)
                frame_index = int(frame_path.stem)
                if record.get("video_id") != args.video or int(record.get("frame_idx", -1)) != frame_index:
                    raise RuntimeError(f"Prediction/frame mismatch at {args.video}:{frame_index}")

                frame = first_frame if frame_count == 0 else cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
                if frame is None or frame.shape[:2] != (height, width):
                    raise RuntimeError(f"Could not decode frame with expected size: {frame_path}")
                detections = [d for d in record.get("detections", []) if float(d["conf"]) >= args.conf]
                for detection in detections:
                    draw_detection(frame, detection)
                box_count += len(detections)

                header = (
                    f"{args.model} | {args.video.upper()} | frame {frame_index + 1}/{len(frame_paths)}"
                    f" | conf >= {args.conf:.2f} | ROI only | detections {len(detections)}"
                )
                cv2.rectangle(frame, (0, 0), (width, 44), (18, 24, 32), -1)
                cv2.putText(frame, header, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (245, 245, 245), 2, cv2.LINE_AA)

                if not encoder.stdin:
                    raise RuntimeError("ffmpeg stdin was not opened")
                encoder.stdin.write(frame.tobytes())
                if not first_preview_saved:
                    if not cv2.imwrite(str(preview), frame, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                        raise RuntimeError(f"Could not write preview image: {preview}")
                    first_preview_saved = True

                frame_count += 1
                if frame_count % 300 == 0:
                    print(f"Rendered {frame_count}/{len(frame_paths)} frames", flush=True)

            if predictions.readline():
                raise RuntimeError("Prediction JSONL has more rows than source frames")
            encoder.stdin.close()
            return_code = encoder.wait()
        except BaseException:
            if encoder.stdin and not encoder.stdin.closed:
                encoder.stdin.close()
            encoder.kill()
            encoder.wait()
            raise

    if return_code != 0:
        details = log_path.read_text(encoding="utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg exited with code {return_code}: {details[-4000:]}")
    partial.replace(output)
    log_path.unlink(missing_ok=True)
    metadata = {
        "model": args.model,
        "video": args.video,
        "source_frames": frame_count,
        "fps": args.fps,
        "duration_seconds": frame_count / args.fps,
        "minimum_confidence": args.conf,
        "roi_filtered": True,
        "track_ids": False,
        "displayed_boxes": box_count,
        "codec": "H.264/libx264",
        "video_file": output.name,
        "preview_image": preview.name,
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
