"""Compare detector approaches on one full source video at 1 FPS.

Outputs are unverified model proposals for visual comparison only. This script
does not create ground truth, tracker IDs, or CVAT tasks.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

HF_HOME = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "CampusFlow-GroundingDINO/hf-cache"
TRANSFORMERS_SITE = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "CampusFlow-GroundingDINO/python-packages"
os.environ["HF_HOME"] = str(HF_HOME)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
sys.path.insert(0, str(TRANSFORMERS_SITE))

import cv2
import numpy as np
import torch
from ultralytics import YOLO, YOLOE


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
VIDEO_ID = "hust_002"
MAP_LABEL = "candidate"
MAP_FPS = 10.0
SAMPLE_FPS = 1.0
FRAME_STRIDE = int(MAP_FPS / SAMPLE_FPS)
IMG_SIZE = 1280
NATIVE_SIZE = 1920
CONF = 0.10
GDINO_THRESHOLD = 0.25
GDINO_TEXT_THRESHOLD = 0.25
MAX_DET = 600
PROMPTS = ["person", "motorcycle", "car", "bus", "truck", "bicycle"]
COCO_IDS = [0, 1, 2, 3, 5, 7]  # person, bicycle, car, motorcycle, bus, truck
METHODS = [
    "yolo26x_1280",
    "yolo26x_1920",
    "yolo26x_1280_crop_supplement",
    "yoloe26x_1280",
    "grounding_dino_tiny",
]
METHOD_TITLES = {
    "yolo26x_1280": "YOLO26x · full frame 1280",
    "yolo26x_1920": "YOLO26x · full frame 1920",
    "yolo26x_1280_crop_supplement": "YOLO26x · 1280 + 2 square crops",
    "yoloe26x_1280": "YOLOE-26x · text prompts · 1280",
    "grounding_dino_tiny": "Grounding DINO Tiny · text prompt",
}
COLORS = {
    "person": (255, 90, 20),
    "bicycle": (190, 80, 230),
    "car": (255, 160, 0),
    "motorcycle": (20, 220, 220),
    "bus": (220, 60, 220),
    "truck": (30, 145, 255),
}

OUT = PROJECT / "review/model_detector_single_video/hust_002_20261124"
GDINO_REPO = "IDEA-Research/grounding-dino-tiny"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json_atomic(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def read_exact(stream, count: int) -> bytes | None:
    parts = []
    have = 0
    while have < count:
        part = stream.read(count - have)
        if not part:
            if have == 0:
                return None
            raise RuntimeError(f"FFmpeg ended mid-frame ({have}/{count} bytes)")
        parts.append(part)
        have += len(part)
    return b"".join(parts)


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def yolo_records(result, names, offset=(0, 0)):
    records = []
    if result.boxes is None:
        return records
    ox, oy = offset
    for i in range(len(result.boxes)):
        cls_id = int(result.boxes.cls[i].item())
        name = names[cls_id]
        x1, y1, x2, y2 = map(float, result.boxes.xyxy[i].tolist())
        records.append({
            "class": str(name),
            "raw_label": str(name),
            "conf": round(float(result.boxes.conf[i].item()), 4),
            "xyxy": [round(x1 + ox, 1), round(y1 + oy, 1), round(x2 + ox, 1), round(y2 + oy, 1)],
        })
    return records


def merge_crop_supplements(primary, crop_rows, match_iou=0.40):
    fused = [dict(x) for x in primary]
    added = []
    for row in sorted(crop_rows, key=lambda x: x["conf"], reverse=True):
        if any(x["class"] == row["class"] and iou(x["xyxy"], row["xyxy"]) >= match_iou for x in fused):
            continue
        if any(x["class"] == row["class"] and iou(x["xyxy"], row["xyxy"]) >= match_iou for x in added):
            continue
        added.append({**row, "source": "square_crop"})
    fused.extend(added)
    return fused, len(added)


def grounding_dino_records(model, processor, image_bgr):
    from PIL import Image

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    prompt = "person. motorcycle. car. bus. truck. bicycle."
    inputs = processor(images=pil, text=prompt, return_tensors="pt").to("cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        outputs = model(**inputs)
    result = processor.post_process_grounded_object_detection(
        outputs,
        input_ids=inputs.input_ids,
        threshold=GDINO_THRESHOLD,
        text_threshold=GDINO_TEXT_THRESHOLD,
        target_sizes=[image_bgr.shape[:2]],
    )[0]
    phrases = result.get("text_labels")
    if phrases is None:
        phrases = [str(int(x)) for x in result["labels"].tolist()]
    rows = []
    for phrase, score, box in zip(phrases, result["scores"].tolist(), result["boxes"].tolist()):
        raw = str(phrase).strip().lower()
        rows.append({
            "class": raw,
            "raw_label": raw,
            "conf": round(float(score), 4),
            "xyxy": [round(float(v), 1) for v in box],
        })
    return rows


def draw_overlay(image, rows):
    canvas = image.copy()
    height, width = canvas.shape[:2]
    for row in rows:
        x1, y1, x2, y2 = [int(round(v)) for v in row["xyxy"]]
        x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
        y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
        label = row.get("raw_label", row["class"])
        color_key = row["class"] if row["class"] in COLORS else next((c for c in COLORS if c in label), "")
        color = COLORS.get(color_key, (90, 220, 90))
        thickness = 3 if row.get("source") == "square_crop" else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        cv2.putText(canvas, f"{label} {row['conf']:.2f}", (x1, max(20, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return cv2.resize(canvas, (1280, 720), interpolation=cv2.INTER_AREA)


def count_classes(rows):
    return dict(Counter(x["class"] for x in rows))


def same_class_iou_matches(a, b, threshold=0.5):
    unused = set(range(len(b)))
    matched = 0
    for left in sorted(a, key=lambda x: x["conf"], reverse=True):
        candidates = [(iou(left["xyxy"], b[j]["xyxy"]), j) for j in unused if b[j]["class"] == left["class"]]
        if candidates:
            score, j = max(candidates)
            if score >= threshold:
                matched += 1
                unused.remove(j)
    return matched


def write_viewer(frame_meta):
    data = json.dumps({"frames": frame_meta, "methods": METHODS, "titles": METHOD_TITLES}, ensure_ascii=False)
    html = r'''<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HUST_002 · detector test</title><style>
:root{color-scheme:dark;--bg:#111820;--panel:#1b2631;--line:#344454;--muted:#a8b5c0;--text:#eef4f8;--accent:#58c4ff}*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.45 system-ui,Segoe UI,sans-serif}header{position:sticky;top:0;background:#111820ef;padding:14px 18px;border-bottom:1px solid var(--line);z-index:2}
h1{font-size:20px;margin:0 0 4px}.note{color:var(--muted);font-size:13px;margin:0 0 10px}.controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
select,button{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:7px;padding:8px 10px;font:inherit}button{cursor:pointer}#meta{color:var(--muted);font-size:13px;margin-top:9px}
main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;padding:14px}figure{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:8px;overflow:hidden}figcaption{padding:8px 10px;font-size:13px;font-weight:650}img{display:block;width:100%;height:auto;cursor:zoom-in}figure.zoom{grid-column:1/-1}figure.zoom img{max-height:none;cursor:zoom-out}@media(max-width:850px){main{grid-template-columns:1fr}}
</style></head><body><header><h1>HUST_002 — so sánh detector trên 1 video</h1>
<p class="note">188 thời điểm, lấy mẫu 1 FPS trên toàn clip. Box chỉ là model proposal; không có nhãn tay hoặc ID track. Conf của Grounding DINO khác thang với YOLO.</p>
<div class="controls"><button id="prev">← Trước</button><label>Thời điểm <select id="frame"></select></label><button id="next">Sau →</button><label>Phương pháp <select id="method"></select></label></div><div id="meta"></div></header>
<main id="gallery"></main><script>const DATA=__DATA__;const frames=DATA.frames,fs=document.querySelector('#frame'),ms=document.querySelector('#method'),gallery=document.querySelector('#gallery'),meta=document.querySelector('#meta');
frames.forEach((f,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`${f.timestamp_s.toFixed(1)} s · frame ${f.frame_idx}`;fs.append(o)});DATA.methods.forEach(m=>{const o=document.createElement('option');o.value=m;o.textContent=DATA.titles[m];ms.append(o)});
function draw(){const f=frames[Number(fs.value)||0],m=ms.value;meta.textContent=`${f.video_id} · ${f.timestamp_s.toFixed(1)} s · ${f.width}×${f.height} · ${DATA.titles[m]} · ${f.counts[m]} box`;
gallery.innerHTML='';for(const [title,src] of [['Ảnh gốc',f.source],['Box đề xuất — '+DATA.titles[m],f.overlays[m]]]){const fig=document.createElement('figure'),cap=document.createElement('figcaption'),img=document.createElement('img');cap.textContent=title;img.src=src;img.onclick=()=>fig.classList.toggle('zoom');fig.append(cap,img);gallery.append(fig)}}
fs.onchange=draw;ms.onchange=draw;document.querySelector('#prev').onclick=()=>{fs.selectedIndex=Math.max(0,fs.selectedIndex-1);draw()};document.querySelector('#next').onclick=()=>{fs.selectedIndex=Math.min(fs.options.length-1,fs.selectedIndex+1);draw()};window.onkeydown=e=>{if(e.key==='ArrowLeft')document.querySelector('#prev').click();if(e.key==='ArrowRight')document.querySelector('#next').click()};draw();
</script></body></html>'''.replace("__DATA__", data)
    (OUT / "index.html").write_text(html, encoding="utf-8")


def main():
    warnings.filterwarnings("ignore", message=".*'half' is deprecated.*")
    OUT.mkdir(parents=True, exist_ok=True)
    raw_dir = OUT / "raw_frames"
    raw_dir.mkdir(exist_ok=True)
    overlay_dirs = {m: OUT / "overlays" / m for m in METHODS}
    for directory in overlay_dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    manifest = read_csv(PROJECT / "data/manifest.csv")
    video_row = next(row for row in manifest if row["video_id"] == VIDEO_ID)
    source_path = WORKSPACE / Path(video_row["source_path"])
    map_path = PROJECT / f"data/frame_mapping_sampled/{MAP_LABEL}/{VIDEO_ID}.csv"
    mapping = read_csv(map_path)[::FRAME_STRIDE]
    expected_frames = len(mapping)
    width, height = int(video_row["width"]), int(video_row["height"])
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if not (WORKSPACE / "yolo26x.pt").is_file() or not (WORKSPACE / "yoloe-26x-seg.pt").is_file():
        raise FileNotFoundError("Expected local yolo26x.pt and yoloe-26x-seg.pt checkpoints in the workspace root")

    try:
        import ultralytics
        from ultralytics import YOLO, YOLOE
    except ImportError as exc:
        raise SystemExit("Ultralytics is not installed in the selected environment") from exc

    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    yolo_path = WORKSPACE / "yolo26x.pt"
    yoloe_path = WORKSPACE / "yoloe-26x-seg.pt"
    print(f"Video: {source_path}", flush=True)
    print(f"Map: {len(read_csv(map_path))} rows at {MAP_FPS:g} FPS; taking every {FRAME_STRIDE}th -> {expected_frames} frames at {SAMPLE_FPS:g} FPS", flush=True)
    print("Loading YOLO26x and YOLOE-26x...", flush=True)
    yolo = YOLO(str(yolo_path))
    yoloe = YOLOE(str(yoloe_path))
    yoloe.set_classes(PROMPTS)
    print("Loading Grounding DINO Tiny...", flush=True)
    processor = AutoProcessor.from_pretrained(GDINO_REPO, cache_dir=str(HF_HOME))
    gdino = AutoModelForZeroShotObjectDetection.from_pretrained(
        GDINO_REPO, dtype=torch.float16, cache_dir=str(HF_HOME)
    ).to("cuda").eval()

    filters = [f"fps={SAMPLE_FPS:g}:round=up:start_time=0"]
    if video_row.get("hdr_flag", "").lower() == "true":
        filters += ["zscale=t=linear:npl=100", "tonemap=tonemap=hable",
                    "zscale=t=bt709:p=bt709:m=bt709:r=tv"]
    filters.append("format=bgr24")
    frame_bytes = width * height * 3
    ffmpeg = os.environ.get("FFMPEG_EXE") or subprocess.check_output(["where.exe", "ffmpeg"], text=True).splitlines()[0]
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-hwaccel", "cuda", "-i", str(source_path),
               "-vf", ",".join(filters), "-frames:v", str(expected_frames), "-an", "-f", "rawvideo",
               "-pix_fmt", "bgr24", "pipe:1"]
    decoder = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=frame_bytes * 2)

    preds = {}
    frame_meta = []
    class_totals = {m: Counter() for m in METHODS}
    method_seconds = Counter()
    tile_supplements_total = 0
    all_start = time.perf_counter()
    try:
        for position, map_row in enumerate(mapping):
            raw = read_exact(decoder.stdout, frame_bytes)
            if raw is None:
                raise RuntimeError(f"FFmpeg stopped at frame {position}/{expected_frames}")
            image = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()
            timestamp_ms = float(map_row["timestamp_ms"])
            filename = f"{VIDEO_ID}_t{round(timestamp_ms):06d}ms.jpg"
            raw_path = raw_dir / filename
            cv2.imwrite(str(raw_path), cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            boxes_by_method = {}

            t0 = time.perf_counter()
            r1280 = yolo.predict(image, imgsz=IMG_SIZE, conf=CONF, device=0, half=True,
                                 classes=COCO_IDS, max_det=MAX_DET, verbose=False)[0]
            elapsed1280 = time.perf_counter() - t0
            boxes_by_method["yolo26x_1280"] = yolo_records(r1280, yolo.names)
            method_seconds["yolo26x_1280"] += elapsed1280

            t0 = time.perf_counter()
            r1920 = yolo.predict(image, imgsz=NATIVE_SIZE, conf=CONF, device=0, half=True,
                                 classes=COCO_IDS, max_det=MAX_DET, verbose=False)[0]
            boxes_by_method["yolo26x_1920"] = yolo_records(r1920, yolo.names)
            method_seconds["yolo26x_1920"] += time.perf_counter() - t0

            side = min(height, width)
            origins = sorted({0, width - side}) if width > height else sorted({0, height - side})
            crops = []
            offsets = []
            for origin in origins:
                x0, y0 = (origin, 0) if width > height else (0, origin)
                crop = image[y0:y0 + side, x0:x0 + side].copy()
                crops.append(crop)
                offsets.append((x0, y0))
            t0 = time.perf_counter()
            crop_results = yolo.predict(crops, imgsz=IMG_SIZE, conf=CONF, device=0, half=True,
                                         classes=COCO_IDS, max_det=MAX_DET, batch=len(crops), verbose=False)
            crop_rows = []
            for crop_result, offset in zip(crop_results, offsets):
                crop_rows.extend(yolo_records(crop_result, yolo.names, offset=offset))
            tiled, added = merge_crop_supplements(boxes_by_method["yolo26x_1280"], crop_rows)
            boxes_by_method["yolo26x_1280_crop_supplement"] = tiled
            tile_supplements_total += added
            method_seconds["yolo26x_1280_crop_supplement"] += elapsed1280 + time.perf_counter() - t0

            t0 = time.perf_counter()
            re = yoloe.predict(image, imgsz=IMG_SIZE, conf=CONF, device="cuda:0", half=True,
                               max_det=MAX_DET, verbose=False)[0]
            boxes_by_method["yoloe26x_1280"] = yolo_records(re, yoloe.names)
            method_seconds["yoloe26x_1280"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            boxes_by_method["grounding_dino_tiny"] = grounding_dino_records(gdino, processor, image)
            method_seconds["grounding_dino_tiny"] += time.perf_counter() - t0

            overlay_paths = {}
            counts = {}
            for method in METHODS:
                rows = boxes_by_method[method]
                class_totals[method].update(row["class"] for row in rows)
                counts[method] = len(rows)
                overlay_path = overlay_dirs[method] / filename
                cv2.imwrite(str(overlay_path), draw_overlay(image, rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
                overlay_paths[method] = f"overlays/{method}/{filename}"

            preds[filename] = boxes_by_method
            frame_meta.append({
                "video_id": VIDEO_ID,
                "frame_idx": int(map_row["canonical_frame_index"]),
                "timestamp_s": timestamp_ms / 1000.0,
                "width": width,
                "height": height,
                "source": f"raw_frames/{filename}",
                "overlays": overlay_paths,
                "counts": counts,
            })
            if (position + 1) % 10 == 0 or position + 1 == expected_frames:
                write_json_atomic(OUT / "predictions_partial.json", preds)
                elapsed = time.perf_counter() - all_start
                print(f"{position + 1}/{expected_frames} frames · {timestamp_ms/1000:.0f}s video · {elapsed/60:.1f} min elapsed", flush=True)

        if read_exact(decoder.stdout, frame_bytes) is not None:
            raise RuntimeError("FFmpeg produced more frames than the selected candidate mapping")
        code = decoder.wait()
        if code != 0:
            raise RuntimeError(f"FFmpeg exited with code {code}")
    finally:
        if decoder.poll() is None:
            decoder.terminate()
            decoder.wait(timeout=15)
        if decoder.stdout:
            decoder.stdout.close()

    matches = {}
    for method in METHODS:
        if method == "yolo26x_1280":
            continue
        matches[method] = sum(
            same_class_iou_matches(frame["yolo26x_1280"], frame[method], 0.5)
            for frame in preds.values()
        )
    summary = {
        "status": "complete",
        "video_id": VIDEO_ID,
        "source_path": str(source_path),
        "source_resolution": [width, height],
        "sample_fps": SAMPLE_FPS,
        "selected_frames": len(frame_meta),
        "video_seconds": float(video_row["duration_sec"]),
        "frame_mapping": str(map_path.relative_to(PROJECT).as_posix()),
        "settings": {
            "yolo_conf_floor": CONF,
            "grounding_dino_box_threshold": GDINO_THRESHOLD,
            "grounding_dino_text_threshold": GDINO_TEXT_THRESHOLD,
            "yolo_imgsz": [IMG_SIZE, NATIVE_SIZE],
            "grounding_dino_prompt": "person. motorcycle. car. bus. truck. bicycle.",
            "track_ids": False,
            "manual_labels": False,
        },
        "counts_by_method": {m: dict(class_totals[m]) for m in METHODS},
        "boxes_by_method": {m: int(sum(class_totals[m].values())) for m in METHODS},
        "seconds_by_method": {m: round(method_seconds[m], 2) for m in METHODS},
        "yolo26x_1280_same_class_iou50_matches": matches,
        "unique_crop_supplements_added": tile_supplements_total,
        "interpretation": "Qualitative detector screening on one holdout video; no ground truth, so counts/agreement are not precision or recall.",
    }
    write_json_atomic(OUT / "predictions.json", preds)
    write_json_atomic(OUT / "summary.json", summary)
    write_viewer(frame_meta)
    (OUT / "README.md").write_text(
        "# HUST_002 detector trial\n\n"
        "One full source video sampled at 1 FPS (188 times). No hand labels, tracker IDs, or CVAT changes.\n\n"
        "Open `index.html` in a browser, select a time and method, and click an image to zoom.\n\n"
        "Methods: YOLO26x at 1280 and 1920; YOLO26x at 1280 with two overlapping square-crop supplements; YOLOE-26x with the six text prompts; Grounding DINO Tiny with the same text categories.\n\n"
        "Confidence scales differ for Grounding DINO. All outputs are candidate boxes; this video has no ground-truth evaluation labels.\n",
        encoding="utf-8",
    )
    print("COMPLETE", OUT, flush=True)
    print("BOXES", json.dumps(summary["boxes_by_method"], ensure_ascii=False), flush=True)
    print("COUNTS", json.dumps(summary["counts_by_method"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
