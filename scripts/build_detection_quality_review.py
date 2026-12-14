#!/usr/bin/env python3
"""Build a readable, interactive visual review page for detector proposals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


METHOD_LABELS = {
    "yolo11n_full_1280": "YOLO11n · toàn khung · 1280",
    "yolo11m_full_1280": "YOLO11m · toàn khung · 1280",
    "yolo11m_full_plus_tiles": "YOLO11m · toàn khung + tile",
}
COLORS = {
    "person": (0, 220, 255),
    "bicycle": (160, 160, 160),
    "motorcycle": (255, 160, 0),
    "car": (255, 70, 210),
    "bus": (50, 150, 255),
    "truck": (255, 80, 70),
}
PROJECT_CLASS = {"motorcycle": 1, "car": 2, "bus": 3, "truck": 4}


def load_font(size: int) -> ImageFont.ImageFont:
    for path in (Path(r"C:\Windows\Fonts\arial.ttf"), Path(r"C:\Windows\Fonts\segoeui.ttf")):
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            pass
    return ImageFont.load_default()


def read_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sample_indices(total: int, requested: int) -> list[int]:
    return sorted({int(round(value)) for value in np.linspace(0, total - 1, min(total, requested))})


def box_iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return intersection / max(area_a + area_b - intersection, 1e-9)


def tile_supplements(record: dict[str, Any], match_iou: float = 0.45) -> list[dict[str, Any]]:
    """Return tile-augmented candidates with no same-class full-frame match."""
    primary = record["methods"].get("yolo11m_full_1280", [])
    tiled = record["methods"].get("yolo11m_full_plus_tiles", [])
    supplements = []
    for detection in tiled:
        overlaps = [
            box_iou(detection["bbox_xyxy"], base["bbox_xyxy"])
            for base in primary
            if detection["raw_class_name"] == base["raw_class_name"]
        ]
        if max(overlaps, default=0.0) < match_iou:
            row = dict(detection)
            row["proposal_layer"] = "tile_supplement"
            row["matched_full_frame_iou"] = round(max(overlaps, default=0.0), 4)
            supplements.append(row)
    return supplements


def review_policy(detection: dict[str, Any]) -> dict[str, Any]:
    row = dict(detection)
    raw_name = row["raw_class_name"]
    row["project_class_id"] = PROJECT_CLASS.get(raw_name)
    row["human_class_review_required"] = raw_name == "person"
    if raw_name == "person":
        row["quality_flags"] = ["pedestrian_vs_vehicle_rider_requires_human_review"]
    return row


def draw_contact_tile(frame: np.ndarray, detections: list[dict[str, Any]], title: str, threshold: float) -> Image.Image:
    target_w, target_h, title_h = 640, 360, 30
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    scale = min(target_w / image.width, target_h / image.height)
    resized = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_w, target_h + title_h), (17, 24, 39))
    xoff, yoff = (target_w - resized.width) // 2, title_h + (target_h - resized.height) // 2
    canvas.paste(resized, (xoff, yoff))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), title, fill=(245, 245, 245), font=load_font(16))
    for row in detections:
        if float(row["confidence"]) < threshold:
            continue
        x1, y1, x2, y2 = row["bbox_xyxy"]
        box = (xoff + int(x1 * scale), yoff + int(y1 * scale), xoff + int(x2 * scale), yoff + int(y2 * scale))
        draw.rectangle(box, outline=COLORS.get(row["raw_class_name"], (240, 240, 240)), width=2)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--clip", required=True, help="Path relative to CampusFlow-MOT")
    parser.add_argument("--sample-count", type=int, default=8)
    parser.add_argument("--contact-threshold", type=float, default=0.30)
    args = parser.parse_args()
    if args.sample_count < 1 or not 0 < args.contact_threshold < 1:
        parser.error("sample-count must be positive and contact-threshold must be in (0,1)")

    project_dir = args.project_dir.resolve()
    pred_root = project_dir / "predictions/draft_detection_quality" / args.run_id
    review_root = project_dir / "review/detection_quality" / args.run_id
    clip_path = (project_dir / args.clip).resolve()
    input_path = pred_root / "proposals.jsonl"
    if not input_path.is_file() or not clip_path.is_file():
        raise SystemExit(f"Missing proposal JSONL or pilot clip: {input_path}; {clip_path}")
    records = read_records(input_path)
    if not records:
        raise SystemExit("Proposal file is empty")
    indices = sample_indices(len(records), args.sample_count)
    expected = [int(row["frame_idx"]) for row in records]
    if expected != list(range(len(records))):
        raise SystemExit("Proposal frames are not contiguous from zero")

    raw_root = review_root / "raw_frames"
    raw_root.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open pilot clip: {clip_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    samples: dict[int, dict[str, Any]] = {}
    for frame_idx in range(max(indices) + 1):
        ok, frame = cap.read()
        if not ok:
            cap.release()
            raise SystemExit(f"Pilot clip ended before requested frame {frame_idx}")
        if frame_idx in indices:
            image_path = raw_root / f"frame_{frame_idx:04d}.jpg"
            if not cv2.imwrite(str(image_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 96]):
                raise SystemExit(f"Could not save raw frame {image_path}")
            samples[frame_idx] = {
                "frame_idx": frame_idx,
                "timestamp_ms": records[frame_idx]["timestamp_ms"],
                "image": image_path.relative_to(review_root).as_posix(),
                "methods": {
                    method: [review_policy(detection) for detection in detections]
                    for method, detections in records[frame_idx]["methods"].items()
                },
                "tile_supplements": [review_policy(detection) for detection in tile_supplements(records[frame_idx])],
            }
    cap.release()

    # Preserve every candidate while avoiding an unsupported automatic person -> pedestrian mapping.
    corrected_path = pred_root / "proposals_review_ready.jsonl"
    with corrected_path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            row = dict(record)
            row["methods"] = {
                method: [review_policy(detection) for detection in detections]
                for method, detections in record["methods"].items()
            }
            row["tile_supplements"] = [review_policy(detection) for detection in tile_supplements(record)]
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    methods = list(records[0]["methods"])
    contact_cols, cell_w, cell_h = len(methods), 640, 390
    sheet = Image.new("RGB", (contact_cols * cell_w, len(indices) * cell_h + 70), (9, 12, 18))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 10), f"{args.video_id} | {len(records)} frames | contact sheet lọc conf ≥ {args.contact_threshold:.2f}", fill="white", font=load_font(22))
    draw.text((12, 40), "Màu box: người (cyan), xe máy (cam), ô tô (hồng), bus (xanh), truck (đỏ), bicycle (xám).", fill=(195, 205, 220), font=load_font(16))
    top = 70
    for row_idx, frame_idx in enumerate(indices):
        frame = cv2.imread(str(review_root / samples[frame_idx]["image"]))
        for col_idx, method in enumerate(methods):
            rows = records[frame_idx]["methods"][method]
            title = f"frame {frame_idx} · {METHOD_LABELS.get(method, method)}"
            cell = draw_contact_tile(frame, rows, title, args.contact_threshold)
            sheet.paste(cell, (col_idx * cell_w, top + row_idx * cell_h))
    contact_path = review_root / f"contact_sheet_conf_{args.contact_threshold:.2f}.jpg"
    sheet.save(contact_path, quality=90)

    data = json.dumps(list(samples.values()), ensure_ascii=False, separators=(",", ":"))
    primary_methods = ["yolo11n_full_1280", "yolo11m_full_1280"]
    method_options = "".join(f"<option value='{m}'>{METHOD_LABELS.get(m, m)}</option>" for m in primary_methods)
    class_options = "".join(
        f"<label><input class='classcheck' type='checkbox' value='{name}' {'checked' if name != 'bicycle' else ''}> {name}</label>"
        for name in COLORS
    )
    page = f"""<!doctype html>
<html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Detect review {args.video_id}</title>
<style>
body{{font:15px Segoe UI,Arial;background:#111827;color:#f3f4f6;margin:18px}}main{{max-width:1500px;margin:auto}}.warn{{color:#fbbf24}}.controls{{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin:16px 0}}select,input{{background:#1f2937;color:white;padding:7px}}label{{display:flex;gap:5px;align-items:center}}.classes{{display:flex;gap:12px;flex-wrap:wrap;margin:10px 0}}.stage{{position:relative;width:100%;line-height:0}}#raw{{display:block;width:100%;height:auto}}#overlay{{position:absolute;inset:0;width:100%;height:100%;cursor:crosshair}}#detail{{line-height:1.4;min-height:24px;color:#cbd5e1}}a{{color:#93c5fd}}
</style><main>
<h1>Detect review — {args.video_id}</h1>
<p class="warn">Pseudo-label chưa xác minh, không phải Ground Truth. Box person giữ class gốc; phải kiểm tra người đi bộ hay người ngồi trên xe.</p>
<p>{len(records)} frame liên tục ở {fps:g} FPS, nguồn {width}×{height}. Box toàn khung là lớp chính. Tile supplement được tách riêng, không tự nhập vào box chính; bật lớp nét đứt để xem candidate bổ sung và kiểm tra thủ công. Contact sheet mặc định chỉ vẽ box conf ≥ {args.contact_threshold:.2f}; viewer giữ candidate từ 0.10.</p>
<div class="controls"><label>Frame <select id="frame"></select></label><label>Phương án chính <select id="method">{method_options}</select></label><label>Ngưỡng hiển thị <input id="conf" type="range" min="10" max="90" value="30"><span id="confval">0.30</span></label><label><input id="labels" type="checkbox" checked> Hiện tên lớp/conf</label><label><input id="tiles" type="checkbox"> Hiện tile supplement nét đứt</label></div>
<div class="classes">{class_options}</div>
<div class="stage"><img id="raw"><canvas id="overlay"></canvas></div><p id="detail">Bấm vào một box để xem lớp, confidence và tọa độ.</p>
<p><a href="{contact_path.name}" target="_blank">Mở contact sheet các frame mẫu</a></p>
<script>
const samples={data};
const frameSel=document.getElementById('frame'),methodSel=document.getElementById('method'),raw=document.getElementById('raw'),canvas=document.getElementById('overlay'),ctx=canvas.getContext('2d'),conf=document.getElementById('conf'),confval=document.getElementById('confval'),detail=document.getElementById('detail'),tiles=document.getElementById('tiles');
const colors={{person:'#00dcff',bicycle:'#a0a0a0',motorcycle:'#ffa000',car:'#ff46d2',bus:'#3296ff',truck:'#ff5046'}};let visible=[];
for(const s of samples){{const o=document.createElement('option');o.value=s.frame_idx;o.text=`Frame ${{s.frame_idx}} · ${{(s.timestamp_ms/1000).toFixed(1)}}s`;frameSel.appendChild(o)}}
function selectedSample(){{return samples.find(s=>s.frame_idx===Number(frameSel.value))}}
function allowedClasses(){{return new Set([...document.querySelectorAll('.classcheck:checked')].map(x=>x.value))}}
function redraw(){{const s=selectedSample();if(!s||!raw.complete||!raw.naturalWidth)return;canvas.width=raw.naturalWidth;canvas.height=raw.naturalHeight;ctx.clearRect(0,0,canvas.width,canvas.height);const threshold=Number(conf.value)/100;const allowed=allowedClasses();const method=methodSel.value;const primary=(s.methods[method]||[]).filter(d=>d.confidence>=threshold&&allowed.has(d.raw_class_name)).map(d=>({{...d,proposal_layer:'full_frame'}}));const supplement=method==='yolo11m_full_1280'&&tiles.checked?(s.tile_supplements||[]).filter(d=>d.confidence>=threshold&&allowed.has(d.raw_class_name)).map(d=>({{...d,proposal_layer:'tile_supplement'}})):[];const list=primary.concat(supplement);visible=list;const lw=Math.max(2,canvas.width/960*1.5);ctx.lineWidth=lw;ctx.font=`${{Math.round(canvas.width/960*16)}}px Segoe UI,Arial`;for(const d of list){{const [x1,y1,x2,y2]=d.bbox_xyxy;const color=colors[d.raw_class_name]||'#fff';ctx.strokeStyle=color;ctx.setLineDash(d.proposal_layer==='tile_supplement'?[lw*4,lw*2]:[]);ctx.strokeRect(x1,y1,x2-x1,y2-y1);ctx.setLineDash([]);if(document.getElementById('labels').checked){{const prefix=d.proposal_layer==='tile_supplement'?'tile ':'';const text=`${{prefix}}${{d.raw_class_name}} ${{d.confidence.toFixed(2)}}`;const tw=ctx.measureText(text).width+8;const ty=Math.max(43,y1-lw-22);ctx.fillStyle='rgba(12,12,12,.88)';ctx.fillRect(x1,ty,tw,22*lw/2);ctx.fillStyle=color;ctx.fillText(text,x1+4,ty+16*lw/2)}}}}tiles.disabled=method!=='yolo11m_full_1280';confval.textContent=threshold.toFixed(2);detail.textContent=`${{list.length}} box đang hiện / ${{primary.length}} box chính + ${{supplement.length}} tile supplement ở frame ${{s.frame_idx}}.`}}
function loadFrame(){{const s=selectedSample();if(!s)return;raw.onload=redraw;raw.src=s.image;redraw()}}
frameSel.onchange=loadFrame;methodSel.onchange=redraw;conf.oninput=redraw;tiles.onchange=redraw;document.querySelectorAll('.classcheck,#labels').forEach(e=>e.onchange=redraw);raw.onresize=redraw;
canvas.addEventListener('click',e=>{{const r=canvas.getBoundingClientRect();const x=(e.clientX-r.left)*canvas.width/r.width,y=(e.clientY-r.top)*canvas.height/r.height;const hits=visible.filter(d=>{{const b=d.bbox_xyxy;return x>=b[0]&&x<=b[2]&&y>=b[1]&&y<=b[3]}}).sort((a,b)=>((a.bbox_xyxy[2]-a.bbox_xyxy[0])*(a.bbox_xyxy[3]-a.bbox_xyxy[1]))-((b.bbox_xyxy[2]-b.bbox_xyxy[0])*(b.bbox_xyxy[3]-b.bbox_xyxy[1])));if(!hits.length){{detail.textContent='Không có box tại điểm vừa bấm.';return}}const d=hits[0];detail.textContent=`${{d.proposal_layer==='tile_supplement'?'Tile supplement · ':''}}${{d.raw_class_name}} · conf ${{d.confidence.toFixed(3)}} · xyxy [${{d.bbox_xyxy.map(v=>Math.round(v)).join(', ')}}] · class cần duyệt thủ công: ${{d.human_class_review_required?'có':'không'}}`}});
loadFrame();
</script></main></html>"""
    (review_root / "index.html").write_text(page, encoding="utf-8")
    print(json.dumps({
        "run_id": args.run_id,
        "frames": len(records),
        "sample_frames": indices,
        "review_page": str((review_root / "index.html").relative_to(project_dir)),
        "contact_sheet": str(contact_path.relative_to(project_dir)),
        "review_ready_jsonl": str(corrected_path.relative_to(project_dir)),
        "warning": "person detections are deliberately not mapped automatically to the pedestrian class",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
