#!/usr/bin/env python3
"""Run a visual-only detector proposal comparison on a fixed pilot segment.

This creates unverified annotation suggestions. It does not calculate detection
metrics, modify Gold labels, or train/select the research model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


COCO_CLASSES = [0, 1, 2, 3, 5, 7]
CLASS_COLORS = {
    "person": (0, 220, 255),
    "bicycle": (160, 160, 160),
    "motorcycle": (255, 160, 0),
    "car": (255, 70, 210),
    "bus": (50, 150, 255),
    "truck": (255, 80, 70),
}
METHODS = ["yolo11n_full_1280", "yolo11m_full_1280", "yolo11m_full_plus_tiles"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_font(size: int) -> ImageFont.ImageFont:
    for path in (Path(r"C:\Windows\Fonts\arial.ttf"), Path(r"C:\Windows\Fonts\segoeui.ttf")):
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            pass
    return ImageFont.load_default()


def class_name(name_map: dict[int, str], raw_id: int) -> str:
    return name_map[raw_id].strip().lower().replace(" ", "_")


def results_to_detections(result: Any, name_map: dict[int, str], offset: tuple[int, int] = (0, 0)) -> list[dict[str, Any]]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    ox, oy = offset
    height, width = result.orig_shape
    detections = []
    for box, score, raw_id in zip(xyxy, conf, cls):
        x1, y1, x2, y2 = map(float, box)
        detections.append({
            "raw_class_id": int(raw_id),
            "raw_class_name": class_name(name_map, int(raw_id)),
            "confidence": float(score),
            "bbox_xyxy": [
                max(0.0, min(float(width + ox), x1 + ox)),
                max(0.0, min(float(height + oy), y1 + oy)),
                max(0.0, min(float(width + ox), x2 + ox)),
                max(0.0, min(float(height + oy), y2 + oy)),
            ],
        })
    return detections


def iou_xyxy(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def classwise_nms(detections: list[dict[str, Any]], threshold: float = 0.55) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for name in sorted({row["raw_class_name"] for row in detections}):
        candidates = sorted(
            (row for row in detections if row["raw_class_name"] == name),
            key=lambda row: row["confidence"],
            reverse=True,
        )
        selected: list[dict[str, Any]] = []
        while candidates:
            current = candidates.pop(0)
            selected.append(current)
            candidates = [
                row for row in candidates
                if iou_xyxy(current["bbox_xyxy"], row["bbox_xyxy"]) <= threshold
            ]
        kept.extend(selected)
    return sorted(kept, key=lambda row: row["confidence"], reverse=True)


def tile_origins(length: int, tile_length: int, overlap: float = 1 / 3) -> list[int]:
    if length <= tile_length:
        return [0]
    step = max(1, round(tile_length * (1 - overlap)))
    positions = list(range(0, max(1, length - tile_length + 1), step))
    last = length - tile_length
    if positions[-1] != last:
        positions.append(last)
    return positions


def draw_overlay(frame: np.ndarray, detections: list[dict[str, Any]], title: str) -> Image.Image:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    font = load_font(20)
    title_font = load_font(26)
    draw.rectangle((0, 0, image.width, 42), fill=(17, 24, 39))
    draw.text((12, 7), title, fill=(255, 255, 255), font=title_font)
    for row in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in row["bbox_xyxy"]]
        color = CLASS_COLORS.get(row["raw_class_name"], (245, 245, 245))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        label = f"{row['raw_class_name']} {row['confidence']:.2f}"
        label_y = max(43, y1 - 23)
        label_width = min(image.width - x1, int(len(label) * 12 + 8))
        draw.rectangle((x1, label_y, x1 + label_width, label_y + 22), fill=(17, 17, 17))
        draw.text((x1 + 3, label_y + 1), label, fill=color, font=font)
    return image


def load_and_infer(model: Any, images: list[np.ndarray], imgsz: int, conf: float, batch: int, device: str) -> list[Any]:
    if not images:
        return []
    return list(model.predict(
        source=images,
        imgsz=imgsz,
        conf=conf,
        iou=0.70,
        classes=COCO_CLASSES,
        max_det=300,
        device=device,
        half=True,
        batch=min(batch, len(images)),
        verbose=False,
        save=False,
    ))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", default="review/cvat_import/huce_002_pilot.mp4")
    parser.add_argument("--video-id", default="huce_002")
    parser.add_argument("--segment-id", default="huce_002_pilot")
    parser.add_argument("--run-id", default="huce002-y11m-tiles-review-20261116")
    parser.add_argument("--weights-n", type=Path, default=Path.home() / "AppData/Local/CampusFlow-Annotation/yolo11n.pt")
    parser.add_argument("--weights-m", default="yolo11m.pt", help="Local path or Ultralytics pretrained model name")
    parser.add_argument("--frames", type=int, default=250)
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz-full", type=int, default=1280)
    parser.add_argument("--imgsz-tile", type=int, default=1024)
    parser.add_argument("--tile-width", type=int, default=1152)
    parser.add_argument("--tile-height", type=int, default=648)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.run_id):
        parser.error("--run-id may contain only letters, digits, underscore, and hyphen")
    if args.frames < 1 or args.batch < 1 or not 0 < args.conf < 1:
        parser.error("frames and batch must be positive, conf must be in (0,1)")

    script_path = Path(__file__).resolve()
    project_dir = script_path.parents[1]
    clip_path = (project_dir / args.clip).resolve()
    weights_n = args.weights_n.expanduser().resolve()
    if not clip_path.is_file() or not weights_n.is_file():
        raise SystemExit(f"Missing input clip or YOLO11n weights: {clip_path}; {weights_n}")
    pred_root = project_dir / "predictions/draft_detection_quality" / args.run_id
    review_root = project_dir / "review/detection_quality" / args.run_id
    if pred_root.exists() or review_root.exists():
        raise SystemExit(f"Refusing to overwrite an existing run: {pred_root}")
    pred_root.mkdir(parents=True, exist_ok=False)
    (review_root / "overlays").mkdir(parents=True)
    (review_root / "raw_frames").mkdir()

    try:
        import torch
        import ultralytics
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Torch and Ultralytics must be installed in the annotation environment") from exc
    if not torch.cuda.is_available() and args.device != "cpu":
        raise SystemExit("CUDA is unavailable; refusing the requested GPU run")

    print(f"Loading YOLO11n from {weights_n}", flush=True)
    model_n = YOLO(str(weights_n))
    print(f"Loading YOLO11m from {args.weights_m}", flush=True)
    model_m = YOLO(args.weights_m)
    names = model_m.names
    name_map = ({int(k): str(v) for k, v in names.items()} if isinstance(names, dict)
                else {i: str(v) for i, v in enumerate(names)})

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open pilot clip: {clip_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    available = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target_frames = min(args.frames, available)
    sample_frames = set(int(round(value)) for value in np.linspace(0, target_frames - 1, min(8, target_frames)))
    totals = {method: Counter() for method in METHODS}
    overlay_images: dict[int, dict[str, Path]] = {}
    start = time.time()

    with (pred_root / "proposals.jsonl").open("x", encoding="utf-8", newline="\n") as output:
        processed = 0
        while processed < target_frames:
            frames: list[np.ndarray] = []
            for _ in range(min(args.batch, target_frames - processed)):
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
            if not frames:
                break

            n_results = load_and_infer(model_n, frames, args.imgsz_full, args.conf, args.batch, args.device)
            m_results = load_and_infer(model_m, frames, args.imgsz_full, args.conf, args.batch, args.device)
            n_rows = [results_to_detections(result, name_map) for result in n_results]
            m_rows = [results_to_detections(result, name_map) for result in m_results]

            tile_jobs: list[tuple[int, int, int, np.ndarray]] = []
            for local_idx, frame in enumerate(frames):
                h, w = frame.shape[:2]
                tile_w, tile_h = min(args.tile_width, w), min(args.tile_height, h)
                for y0 in tile_origins(h, tile_h):
                    for x0 in tile_origins(w, tile_w):
                        tile_jobs.append((local_idx, x0, y0, frame[y0:y0 + tile_h, x0:x0 + tile_w].copy()))
            tile_results = load_and_infer(model_m, [job[3] for job in tile_jobs], args.imgsz_tile, args.conf, args.batch, args.device)
            fused_rows = [list(rows) for rows in m_rows]
            for job, result in zip(tile_jobs, tile_results):
                local_idx, x0, y0, _ = job
                fused_rows[local_idx].extend(results_to_detections(result, name_map, (x0, y0)))
            fused_rows = [classwise_nms(rows, 0.55) for rows in fused_rows]
            method_rows = {METHODS[0]: n_rows, METHODS[1]: m_rows, METHODS[2]: fused_rows}

            for local_idx, frame in enumerate(frames):
                frame_idx = processed + local_idx
                record = {
                    "video_id": args.video_id,
                    "segment_id": args.segment_id,
                    "frame_idx": frame_idx,
                    "timestamp_ms": round(frame_idx * 1000 / fps, 3),
                    "source_role": "external_test_only_annotation_proposal",
                    "ground_truth": False,
                    "methods": {},
                }
                for method, rows in method_rows.items():
                    clean_rows = []
                    for row in rows[local_idx]:
                        clean = {
                            **row,
                            "project_class_id": None if row["raw_class_name"] == "person" else {"motorcycle": 1, "car": 2, "bus": 3, "truck": 4}.get(row["raw_class_name"]),
                            "human_class_review_required": row["raw_class_name"] == "person",
                            "out_of_scope_candidate": row["raw_class_name"] == "bicycle",
                            "annotation_status": "auto_candidate",
                            "source": method,
                        }
                        clean["confidence"] = round(float(clean["confidence"]), 6)
                        clean["bbox_xyxy"] = [round(float(v), 3) for v in clean["bbox_xyxy"]]
                        clean_rows.append(clean)
                        totals[method][clean["raw_class_name"]] += 1
                    record["methods"][method] = clean_rows
                    if frame_idx in sample_frames:
                        image = draw_overlay(frame, clean_rows, f"{method} | frame {frame_idx} | {len(clean_rows)} candidates")
                        image_path = review_root / "overlays" / f"frame_{frame_idx:04d}_{method}.jpg"
                        image.save(image_path, quality=94)
                        overlay_images.setdefault(frame_idx, {})[method] = image_path.relative_to(review_root).as_posix()
                output.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

            processed += len(frames)
            print(f"{args.run_id}: {processed}/{target_frames} frames", flush=True)
    cap.release()

    html = [
        "<!doctype html><html lang='vi'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>Detector review {args.run_id}</title>",
        "<style>body{font:15px Segoe UI,Arial;background:#111827;color:#f3f4f6;margin:24px}main{max-width:1450px;margin:auto}.warn{color:#fbbf24}.controls{display:flex;gap:14px;flex-wrap:wrap;margin:18px 0}select{background:#1f2937;color:white;padding:8px}img{width:100%;height:auto;border:1px solid #374151}a{color:#93c5fd}</style><main>",
        f"<h1>Detect review — {args.video_id} pilot</h1><p class='warn'>Pseudo-label đề xuất, chưa xác minh, không phải Ground Truth. Chỉ dùng để hỗ trợ duyệt; không dùng train hay chấm model.</p>",
        f"<p>{processed} frame ở {fps:g} FPS, nguồn {width}×{height}. Đang so sánh YOLO11n full-frame 1280, YOLO11m full-frame 1280, và YOLO11m full-frame + 4 tile chồng lấn (1024 input). Ngưỡng 0.10 giữ candidate để review.</p>",
        "<div class='controls'><label>Frame mẫu <select id='frame'></select></label><label>Phương án <select id='method'></select></label></div><a id='open' target='_blank'><img id='preview'></a><div id='counts'></div>",
        "<script>",
        f"const frames={json.dumps({str(k): v for k, v in overlay_images.items()})};const methods={json.dumps(METHODS)};",
        "const fs=document.getElementById('frame'),ms=document.getElementById('method'),im=document.getElementById('preview'),ln=document.getElementById('open');for(const f of Object.keys(frames)){let o=document.createElement('option');o.value=f;o.text='Frame '+f;fs.appendChild(o)}for(const m of methods){let o=document.createElement('option');o.value=m;o.text=m;ms.appendChild(o)}function show(){let p=frames[fs.value][ms.value];im.src=p;ln.href=p}fs.onchange=show;ms.onchange=show;show();",
        "</script></main></html>",
    ]
    (review_root / "index.html").write_text("".join(html), encoding="utf-8")

    elapsed = time.time() - start
    metadata = {
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": args.run_id,
        "purpose": "visual-only detector proposal comparison for human annotation review",
        "data_role": "external_test_only",
        "ground_truth": False,
        "research_model_training_or_selection": False,
        "clip_path": str(clip_path),
        "clip_sha256": sha256(clip_path),
        "frames": processed,
        "fps": fps,
        "resolution": [width, height],
        "confidence_floor": args.conf,
        "methods": METHODS,
        "weights_n": str(weights_n),
        "weights_n_sha256": sha256(weights_n),
        "weights_m": args.weights_m,
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "tile_geometry": {"width": args.tile_width, "height": args.tile_height, "overlap_fraction": 1 / 3, "tile_imgsz": args.imgsz_tile, "merge_classwise_nms_iou": 0.55},
        "counts_by_method_and_class": {method: dict(counter) for method, counter in totals.items()},
        "elapsed_seconds": round(elapsed, 2),
        "predictions": str((pred_root / "proposals.jsonl").relative_to(project_dir)),
        "review_page": str((review_root / "index.html").relative_to(project_dir)),
    }
    (pred_root / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"frames": processed, "elapsed_seconds": round(elapsed, 2), "outputs": metadata["predictions"], "review": metadata["review_page"], "counts": metadata["counts_by_method_and_class"]}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
