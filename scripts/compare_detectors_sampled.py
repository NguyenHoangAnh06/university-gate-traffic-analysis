"""Compare pretrained detector proposals on the existing 13-video frame sample.

This is a detector-only visual comparison. It does not create ground-truth labels,
tracker IDs, or CVAT tasks.
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO, YOLOE


PROJECT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = PROJECT / "CampusFlow-MOT/review/full_video_proposal_previews/draft-yolo11n-all13-review-1fps-640-20261116/raw_frames"
OUT_DIR = PROJECT / "CampusFlow-MOT/review/model_detector_comparison/yolo26x_yoloe26x_1280_20261124"
WEIGHTS_YOLO = PROJECT / "yolo26x.pt"
WEIGHTS_YOLOE = PROJECT / "yoloe-26x-seg.pt"
PROMPTS = ["person", "motorcycle", "car", "bus", "truck", "bicycle"]
COCO_CLASS_IDS = [0, 1, 2, 3, 5, 7]  # person, bicycle, car, motorcycle, bus, truck
IMG_SIZE = 1280
CONF = 0.10
MAX_DET = 600
METHODS = ["YOLO26x · 1280", "YOLOE-26x · 1280"]

COLORS = {
    "person": (240, 90, 30),
    "bicycle": (220, 70, 220),
    "car": (255, 165, 0),
    "motorcycle": (50, 210, 210),
    "bus": (210, 70, 210),
    "truck": (40, 160, 255),
}


def draw_overlay(image, detections):
    canvas = image.copy()
    h, w = canvas.shape[:2]
    for d in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in d["xyxy"]]
        x1, x2 = max(0, min(w - 1, x1)), max(0, min(w - 1, x2))
        y1, y2 = max(0, min(h - 1, y1)), max(0, min(h - 1, y2))
        color = COLORS.get(d["class"], (80, 220, 80))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label = f'{d["class"]} {d["conf"]:.2f}'
        baseline = max(19, y1 - 4)
        cv2.putText(canvas, label, (x1, baseline), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, color, 2, cv2.LINE_AA)
    return cv2.resize(canvas, (1280, 720), interpolation=cv2.INTER_AREA)


def convert_result(result, names):
    rows = []
    boxes = result.boxes
    if boxes is None:
        return rows
    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i].item())
        name = names[cls_id] if isinstance(names, (list, tuple)) else names.get(cls_id, str(cls_id))
        conf = float(boxes.conf[i].item())
        xyxy = [round(float(v), 1) for v in boxes.xyxy[i].tolist()]
        rows.append({"class": str(name), "conf": round(conf, 4), "xyxy": xyxy})
    return rows


def intersection_over_union(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-9)


def match_counts(a, b, iou_threshold=0.5):
    unmatched = set(range(len(b)))
    matches = 0
    for left in sorted(a, key=lambda x: x["conf"], reverse=True):
        options = [
            (intersection_over_union(left["xyxy"], b[j]["xyxy"]), j)
            for j in unmatched if b[j]["class"] == left["class"]
        ]
        if options:
            score, j = max(options)
            if score >= iou_threshold:
                matches += 1
                unmatched.remove(j)
    return matches


def write_viewer(frames, summary):
    data = json.dumps({"frames": frames, "methods": METHODS}, ensure_ascii=False)
    html = r'''<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>So sánh detector · 13 video</title><style>
:root{color-scheme:dark;--bg:#111820;--panel:#1b2631;--line:#344454;--muted:#a8b5c0;--text:#eef4f8;--accent:#58c4ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.45 system-ui,Segoe UI,sans-serif}
header{position:sticky;top:0;background:#111820ee;backdrop-filter:blur(8px);padding:14px 18px;border-bottom:1px solid var(--line);z-index:2}
h1{font-size:20px;margin:0 0 5px}.note{color:var(--muted);font-size:13px;margin:0 0 12px}.controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
select,button{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:7px;padding:8px 10px;font:inherit}button{cursor:pointer}
#meta{margin-top:9px;color:var(--muted);font-size:13px}.grid{padding:14px;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
figure{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:8px;overflow:hidden}figcaption{padding:8px 10px;font-weight:650;font-size:13px}
figure img{display:block;width:100%;height:auto;cursor:zoom-in}figure.zoom{grid-column:1/-1}figure.zoom img{max-height:none;cursor:zoom-out}
@media(max-width:1100px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:700px){.grid{grid-template-columns:1fr}}
</style></head><body><header><h1>Ảnh mẫu + box detector (không có nhãn tay / ID track)</h1>
<p class="note">Cùng ảnh, cùng conf=0.10, imgsz=1280. Đây là đề xuất mô hình; chưa phải ground truth và chưa có precision/recall.</p>
<div class="controls"><label>Video <select id="video"></select></label><button id="prev">← Frame trước</button><label>Mẫu <select id="frame"></select></label><button id="next">Frame sau →</button></div><div id="meta"></div></header>
<main id="gallery" class="grid"></main><script>
const DATA=__DATA__;
const videoSel=document.querySelector('#video'),frameSel=document.querySelector('#frame'),gallery=document.querySelector('#gallery'),meta=document.querySelector('#meta');
const videos=[...new Set(DATA.frames.map(x=>x.video))];for(const v of videos){const o=document.createElement('option');o.value=o.textContent=v;videoSel.append(o)}
function inVideo(){return DATA.frames.filter(x=>x.video===videoSel.value)}
function draw(){const list=inVideo();frameSel.innerHTML='';list.forEach((x,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`${i+1}/${list.length} · frame ${x.frame_id}`;frameSel.append(o)});const f=list[Number(frameSel.value)||0];if(!f)return;
meta.textContent=`${f.video} · frame ${f.frame_id} · ${f.width}×${f.height} · box đang hiển thị: ${DATA.methods.map(m=>m+': '+(f.counts[m]||0)).join(' | ')}`;
gallery.innerHTML='';const panels=[['Ảnh gốc',f.source],...DATA.methods.map(m=>[m,f.overlays[m]])];for(const [title,src] of panels){const fig=document.createElement('figure');const cap=document.createElement('figcaption');cap.textContent=title;const img=document.createElement('img');img.src=src;img.alt=title;img.onclick=()=>fig.classList.toggle('zoom');fig.append(cap,img);gallery.append(fig)}}
videoSel.onchange=()=>{frameSel.value='0';draw()};frameSel.onchange=draw;document.querySelector('#prev').onclick=()=>{frameSel.selectedIndex=Math.max(0,frameSel.selectedIndex-1);draw()};document.querySelector('#next').onclick=()=>{frameSel.selectedIndex=Math.min(frameSel.options.length-1,frameSel.selectedIndex+1);draw()};
window.onkeydown=e=>{if(e.key==='ArrowLeft')document.querySelector('#prev').click();if(e.key==='ArrowRight')document.querySelector('#next').click()};draw();
</script></body></html>'''.replace("__DATA__", data)
    (OUT_DIR / "index.html").write_text(html, encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    images = sorted(SAMPLE_DIR.glob("*.jpg"))
    if not images:
        raise SystemExit(f"No sample images in {SAMPLE_DIR}")

    print(f"Found {len(images)} sample frames across {len({p.stem.split('_frame_')[0] for p in images})} videos", flush=True)
    yolo = YOLO(str(WEIGHTS_YOLO))
    yoloe = YOLOE(str(WEIGHTS_YOLOE))
    yoloe.set_classes(PROMPTS)

    results_by_frame = {}
    per_method_totals = {m: Counter() for m in METHODS}
    per_video_totals = defaultdict(lambda: {m: Counter() for m in METHODS})
    frame_meta = []

    for n, path in enumerate(images, 1):
        video = path.stem.split("_frame_")[0]
        frame_id = path.stem.split("_frame_")[-1]
        image = cv2.imread(str(path))
        if image is None:
            print(f"Skipping unreadable image: {path}", flush=True)
            continue
        height, width = image.shape[:2]

        t0 = time.perf_counter()
        r_yolo = yolo.predict(image, imgsz=IMG_SIZE, conf=CONF, device=0,
                              half=True, max_det=MAX_DET, classes=COCO_CLASS_IDS,
                              verbose=False)[0]
        d_yolo = convert_result(r_yolo, yolo.names)

        r_yoloe = yoloe.predict(image, imgsz=IMG_SIZE, conf=CONF, device="cuda:0",
                                half=True, max_det=MAX_DET, verbose=False)[0]
        d_yoloe = convert_result(r_yoloe, yoloe.names)
        elapsed = round(time.perf_counter() - t0, 2)

        overlays = {}
        counts = {}
        for method, detections in ((METHODS[0], d_yolo), (METHODS[1], d_yoloe)):
            safe_method = "yolo26x_1280" if method == METHODS[0] else "yoloe26x_1280"
            overlay_dir = OUT_DIR / "overlays" / safe_method
            overlay_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(overlay_dir / path.name), draw_overlay(image, detections),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            overlays[method] = f"overlays/{safe_method}/{path.name}"
            counts[method] = len(detections)
            for d in detections:
                per_method_totals[method][d["class"]] += 1
                per_video_totals[video][method][d["class"]] += 1

        results_by_frame[path.name] = {METHODS[0]: d_yolo, METHODS[1]: d_yoloe}
        frame_meta.append({
            "video": video,
            "frame_id": frame_id,
            "width": width,
            "height": height,
            "filename": path.name,
            "source": f"../../full_video_proposal_previews/draft-yolo11n-all13-review-1fps-640-20261116/raw_frames/{path.name}",
            "overlays": overlays,
            "counts": counts,
        })
        if n % 8 == 0 or n == len(images):
            print(f"{n}/{len(images)} frames · {video} · {elapsed}s last frame", flush=True)

    frame_summaries = []
    for item in frame_meta:
        det = results_by_frame[item["filename"]]
        match = match_counts(det[METHODS[0]], det[METHODS[1]], 0.5)
        frame_summaries.append({
            "video": item["video"], "frame_id": item["frame_id"],
            "yolo26x_count": len(det[METHODS[0]]),
            "yoloe26x_count": len(det[METHODS[1]]),
            "same_class_iou50_matches": match,
        })

    summary = {
        "status": "completed",
        "created": "2026-11-24",
        "purpose": "visual detector comparison only; not ground truth and not an evaluation against annotations",
        "sample_frames": len(frame_meta),
        "videos": sorted({x["video"] for x in frame_meta}),
        "settings": {"imgsz": IMG_SIZE, "confidence": CONF, "max_det": MAX_DET,
                     "targets": PROMPTS, "tiled_inference": False, "track_ids": False},
        "totals_by_method": {m: dict(c) for m, c in per_method_totals.items()},
        "totals_by_video": {v: {m: dict(c) for m, c in methods.items()}
                            for v, methods in sorted(per_video_totals.items())},
        "same_class_iou50_matches": sum(x["same_class_iou50_matches"] for x in frame_summaries),
        "frames": frame_summaries,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "predictions.json").write_text(json.dumps(results_by_frame, ensure_ascii=False, indent=2), encoding="utf-8")
    write_viewer(frame_meta, summary)
    print("DONE", OUT_DIR, flush=True)
    print("TOTALS", json.dumps(summary["totals_by_method"], ensure_ascii=False), flush=True)
    print("MATCHES IoU>=0.50", summary["same_class_iou50_matches"], flush=True)


if __name__ == "__main__":
    main()
