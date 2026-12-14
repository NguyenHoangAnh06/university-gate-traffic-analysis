#!/usr/bin/env python3
"""Build an interactive, offline viewer for sampled pseudo-label frames."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import cv2


METHODS = {
    "yolo_only": "YOLO only",
    "botsort": "YOLO + BoT-SORT",
    "bytetrack": "YOLO + ByteTrack",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_frame_indices: set[int] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        frame = int(row["frame_idx"])
        if frame in seen_frame_indices:
            raise RuntimeError(f"Duplicate frame {frame} in {path}")
        seen_frame_indices.add(frame)
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="draft-yolo11n-all13-review-1fps-640-20261116")
    parser.add_argument("--samples-per-video", type=int, default=8)
    args = parser.parse_args()
    if args.samples_per_video < 1:
        parser.error("--samples-per-video must be positive")

    project_dir = Path(__file__).resolve().parents[1]
    run_root = project_dir / "predictions/draft_full_video_methods" / args.run_id
    preview_root = project_dir / "review/full_video_proposal_previews" / args.run_id
    raw_root = preview_root / "raw_frames"
    if not run_root.is_dir() or not raw_root.is_dir():
        raise SystemExit(f"Missing completed run or raw preview frames: {run_root}")

    image_files = sorted(raw_root.glob("*_frame_*.jpg"))
    by_video: dict[str, list[tuple[int, Path]]] = {}
    for image_path in image_files:
        match = re.fullmatch(r"(.+)_frame_(\d+)\.jpg", image_path.name)
        if match:
            by_video.setdefault(match.group(1), []).append((int(match.group(2)), image_path))
    if len(by_video) != 13:
        raise RuntimeError(f"Expected preview images for 13 videos, found {len(by_video)}")

    data: dict[str, Any] = {"methods": METHODS, "videos": {}}
    for video_id, samples in sorted(by_video.items()):
        rows_by_method = {
            method: read_jsonl(run_root / method / f"{video_id}.jsonl")
            for method in METHODS
        }
        video_samples = []
        if len(samples) > args.samples_per_video:
            stride = max(1, round((len(samples) - 1) / (args.samples_per_video - 1)))
            samples = samples[::stride][: args.samples_per_video]
        for sample_position, image_path in sorted(samples):
            method_boxes: dict[str, list[dict[str, Any]]] = {}
            timestamps: dict[str, float] = {}
            for method, rows in rows_by_method.items():
                row = rows[sample_position] if sample_position < len(rows) else None
                if row is None:
                    raise RuntimeError(f"No {method} row for {video_id} sample {sample_position}")
                timestamps[method] = float(row.get("source_pts_ms", row.get("frame_timestamp_ms", 0)))
                method_boxes[method] = [
                    {
                        "class": str(box["raw_class_name"]),
                        "project_class_id": box.get("project_class_id"),
                        "track_id": box.get("track_id"),
                        "confidence": float(box.get("confidence", 0)),
                        "bbox_xyxy": [float(value) for value in box["bbox_xyxy"]],
                        "out_of_scope": bool(box.get("out_of_scope_candidate", False)),
                    }
                    for box in row.get("detections", [])
                ]
            image = cv2.imread(str(image_path))
            if image is None:
                raise RuntimeError(f"Could not read preview frame: {image_path}")
            height, width = image.shape[:2]
            video_samples.append(
                {
                    "frame_idx": int(rows_by_method["botsort"][sample_position]["frame_idx"]),
                    "sample_position": sample_position,
                    "timestamp_ms": timestamps["botsort"],
                    "image": f"raw_frames/{image_path.name}",
                    "width": width,
                    "height": height,
                    "detections": method_boxes,
                }
            )
        overview = f"{video_id}_comparison.jpg"
        data["videos"][video_id] = {
            "samples": video_samples,
            "overview": overview if (preview_root / overview).is_file() else None,
            "proposal_jsonl": {
                method: f"../../../predictions/draft_full_video_methods/{args.run_id}/{method}/{video_id}.jsonl"
                for method in METHODS
            },
        }

    example_dir = preview_root / "examples"
    example_dir.mkdir(parents=True, exist_ok=True)
    example_sample = data["videos"]["hust_001"]["samples"][0]
    example_image_path = preview_root / example_sample["image"]
    example_image = cv2.imread(str(example_image_path))
    if example_image is None:
        raise RuntimeError(f"Could not read example frame: {example_image_path}")
    bgr_colors = {
        "person": (220, 190, 35),
        "motorcycle": (30, 165, 255),
        "car": (220, 70, 220),
        "bus": (245, 140, 45),
        "truck": (60, 70, 255),
        "bicycle": (170, 170, 170),
    }
    abbreviations = {
        "person": "P",
        "motorcycle": "Moto",
        "car": "Car",
        "bus": "Bus",
        "truck": "Truck",
        "bicycle": "Bike",
    }
    for detection in example_sample["detections"]["botsort"]:
        x1, y1, x2, y2 = [int(round(value)) for value in detection["bbox_xyxy"]]
        color = bgr_colors.get(detection["class"], (245, 245, 245))
        cv2.rectangle(example_image, (x1, y1), (x2, y2), color, 3)
        track_id = detection["track_id"]
        label = abbreviations.get(detection["class"], detection["class"])
        if track_id is not None:
            label += f" #{track_id}"
        font_scale, thickness = 0.68, 2
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        label_x = max(0, min(example_image.shape[1] - text_width - 6, x1))
        label_y = max(text_height + 5, y1)
        cv2.rectangle(
            example_image,
            (label_x, label_y - text_height - 7),
            (label_x + text_width + 6, label_y + baseline - 2),
            (12, 16, 24),
            -1,
        )
        cv2.putText(
            example_image,
            label,
            (label_x + 3, label_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
    example_path = example_dir / "hust_001_frame0_botsort.jpg"
    if not cv2.imwrite(str(example_path), example_image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise RuntimeError(f"Could not write annotated example: {example_path}")

    embedded = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = r'''<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CampusFlow — xem box và track ID</title>
<style>
:root{color-scheme:dark;--bg:#0b1220;--panel:#111c2e;--line:#25344b;--text:#edf2f7;--muted:#a9b6c9;--accent:#63b3ed}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.45 "Segoe UI",Arial,sans-serif}
header{padding:18px 22px;background:#111827;border-bottom:1px solid var(--line)}h1{font-size:22px;margin:0 0 7px}p{margin:6px 0;color:var(--muted)}
.warning{color:#fbd38d}.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:end;padding:14px 22px;background:var(--panel);border-bottom:1px solid var(--line)}
label.control{display:flex;flex-direction:column;gap:4px;color:var(--muted);font-size:12px}select,input,button{font:inherit;color:var(--text);background:#1c2a40;border:1px solid #40516c;border-radius:7px;padding:8px 10px}button{cursor:pointer}button:hover{border-color:var(--accent)}
.toggle{display:flex;gap:7px;align-items:center;height:36px;padding:0 8px;color:var(--muted)}.toggle input{accent-color:#63b3ed}.spacer{flex:1}.meta{padding:9px 22px;color:var(--muted);background:#0f1929;border-bottom:1px solid var(--line)}
main{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:14px;padding:14px 18px}.viewer,.side{background:var(--panel);border:1px solid var(--line);border-radius:10px;min-width:0}.viewer{padding:10px}.canvas-wrap{height:min(72vh,820px);overflow:auto;background:#070b12;border-radius:6px;display:flex;align-items:flex-start;justify-content:flex-start}.canvas-wrap.fit{justify-content:center}.canvas-wrap canvas{display:block;max-width:none;cursor:crosshair}.side{padding:14px;height:fit-content;position:sticky;top:12px}.side h2{font-size:16px;margin:0 0 8px}.side h3{font-size:13px;margin:16px 0 5px}.side p{font-size:13px;overflow-wrap:anywhere}.legend{display:grid;grid-template-columns:1fr 1fr;gap:6px 10px;margin-top:10px}.legend span{font-size:12px;color:var(--muted)}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
.links{padding:0 22px 22px;display:flex;gap:14px;flex-wrap:wrap}.links a{color:#90cdf4}.small{font-size:12px}.counts{font-variant-numeric:tabular-nums;color:#cbd5e1}.slider{width:170px;padding:0}.tag-list{max-height:28vh;overflow:auto;margin-top:8px}.tag-list button{display:block;width:100%;text-align:left;font-size:12px;margin:4px 0;padding:6px}.tag-list button.active{outline:2px solid var(--accent)}
@media(max-width:950px){main{grid-template-columns:1fr}.side{position:static}.canvas-wrap{height:65vh}}
</style></head>
<body>
<header><h1>Ảnh thật + box + ID — 13 video</h1>
<p class="warning">Đây là pseudo-label chưa xác minh, không phải ground truth. Cả ba hướng dùng chung box YOLO; tracker chỉ thay ID.</p>
<p>Mỗi video có 8 frame rải đều để xem nhanh. Box dùng tọa độ ảnh gốc; kéo thanh confidence để giảm nhiễu, phóng ảnh để xem xe nhỏ. Toàn bộ JSONL 1 FPS có link phía dưới.</p>
<p><a href="examples/hust_001_frame0_botsort.jpg" style="color:#90cdf4">Mở ảnh mẫu thật có box + BoT-SORT ID</a></p></header>
<section class="controls">
 <label class="control">Video<select id="video"></select></label>
 <label class="control">Frame mẫu<select id="frame"></select></label>
 <label class="control">Hướng<select id="method"><option value="yolo_only">YOLO only</option><option value="botsort">YOLO + BoT-SORT</option><option value="bytetrack">YOLO + ByteTrack</option></select></label>
 <button id="prev" title="Frame trước">◀</button><button id="next" title="Frame tiếp">▶</button>
 <label class="control">Min confidence <span id="confValue">0.10</span><input id="confidence" type="range" min="0.10" max="0.90" step="0.05" value="0.10" class="slider"></label>
 <label class="control">Zoom <span id="zoomValue">1.0×</span><input id="zoom" type="range" min="0.75" max="3" step="0.25" value="1" class="slider"></label>
 <label class="toggle"><input id="showLabels" type="checkbox" checked>Class + ID</label>
 <label class="toggle"><input id="showOut" type="checkbox" checked>Hiện candidate ngoài taxonomy</label>
 <span class="spacer"></span><button id="fit">Vừa khung</button>
</section>
<div class="meta" id="meta"></div>
<main><section class="viewer"><div class="canvas-wrap" id="canvasWrap"><canvas id="canvas"></canvas></div></section>
<aside class="side"><h2>Đối tượng được chọn</h2><p id="detail">Bấm vào một box để xem class, confidence, ID và tọa độ.</p>
 <h3>Box trong frame này</h3><p class="counts" id="count"></p><div class="tag-list" id="tagList"></div>
 <h3>Class colors</h3><div class="legend" id="legend"></div><p class="small">Nếu ID đổi hoặc box sai class/extent, sửa thủ công trong CVAT. ID ở đây chỉ là gợi ý của tracker.</p></aside></main>
<section class="links" id="links"></section>
<script>
const DATA = __EMBEDDED_DATA__;
const COLORS={person:"#20d6c7",pedestrian:"#20d6c7",motorcycle:"#ffad33",car:"#f15bb5",bus:"#4dabf7",truck:"#ff6363",bicycle:"#b3bac5",bike:"#b3bac5"};
const videoEl=document.querySelector("#video"),frameEl=document.querySelector("#frame"),methodEl=document.querySelector("#method"),canvas=document.querySelector("#canvas"),ctx=canvas.getContext("2d"),wrap=document.querySelector("#canvasWrap"),img=new Image();
let current=null,selected=-1,displayScale=1,filtered=[];
for(const id of Object.keys(DATA.videos)){const o=document.createElement("option");o.value=id;o.textContent=id;videoEl.append(o)}
document.querySelector("#legend").innerHTML=Object.entries(COLORS).filter(([k])=>["person","motorcycle","car","bus","truck","bicycle"].includes(k)).map(([k,v])=>`<span><i class="dot" style="background:${v}"></i>${k}</span>`).join("");
function video(){return DATA.videos[videoEl.value]}
function loadFrames(){const v=video();frameEl.replaceChildren();for(let i=0;i<v.samples.length;i++){const s=v.samples[i],o=document.createElement("option");o.value=i;o.textContent=`frame ${s.frame_idx} · ${(s.timestamp_ms/1000).toFixed(1)}s`;frameEl.append(o)}document.querySelector("#links").innerHTML=`<strong>${videoEl.value} JSONL:</strong> `+Object.entries(v.proposal_jsonl).map(([m,p])=>`<a href="${p}">${DATA.methods[m]}</a>`).join(" · ");loadFrame()}
function loadFrame(){current=video().samples[Number(frameEl.value)||0];selected=-1;img.onload=draw;img.onerror=()=>{document.querySelector("#meta").textContent="Không mở được ảnh: "+current.image};img.src=current.image;}
function draw(){if(!current||!img.complete||!img.naturalWidth)return;const method=methodEl.value,threshold=Number(document.querySelector("#confidence").value),showOut=document.querySelector("#showOut").checked;filtered=current.detections[method].filter(d=>d.confidence>=threshold&&(showOut||!d.out_of_scope));if(selected>=filtered.length)selected=-1;const fit=Math.min((wrap.clientWidth-24)/img.naturalWidth,(wrap.clientHeight-24)/img.naturalHeight,1);displayScale=Math.max(.15,fit*Number(document.querySelector("#zoom").value));const dpr=window.devicePixelRatio||1;canvas.width=Math.round(img.naturalWidth*displayScale*dpr);canvas.height=Math.round(img.naturalHeight*displayScale*dpr);canvas.style.width=`${img.naturalWidth*displayScale}px`;canvas.style.height=`${img.naturalHeight*displayScale}px`;ctx.setTransform(displayScale*dpr,0,0,displayScale*dpr,0,0);ctx.drawImage(img,0,0);const labels=document.querySelector("#showLabels").checked;const fontSize=13/displayScale;
 filtered.forEach((d,i)=>{const [x1,y1,x2,y2]=d.bbox_xyxy,c=COLORS[d.class]||"#eee",w=x2-x1,h=y2-y1;ctx.lineWidth=(i===selected?4:2)/displayScale;ctx.strokeStyle=c;ctx.strokeRect(x1,y1,w,h);if(labels){const id=d.track_id==null?"":" #"+d.track_id;const tag=`${d.class}${id}`;ctx.font=`600 ${fontSize}px Segoe UI,Arial`;const tw=ctx.measureText(tag).width+8,th=fontSize+7,tx=Math.max(0,Math.min(img.naturalWidth-tw,x1));let ty=y1-th;if(ty<0)ty=Math.min(img.naturalHeight-th,y2);ctx.fillStyle="rgba(5,10,18,.88)";ctx.fillRect(tx,ty,tw,th);ctx.fillStyle=c;ctx.fillText(tag,tx+4,ty+fontSize+1)}});
const ids=new Set(filtered.map(d=>d.track_id).filter(x=>x!==null));document.querySelector("#count").textContent=`${filtered.length} box · ${ids.size} ID trong frame`;
document.querySelector("#meta").textContent=`${videoEl.value} · frame ${current.frame_idx} · ${(current.timestamp_ms/1000).toFixed(3)} giây nguồn · ${methodEl.options[methodEl.selectedIndex].text} · ${filtered.length} box đang hiện`;
const list=document.querySelector("#tagList");list.replaceChildren();filtered.forEach((d,i)=>{const b=document.createElement("button");b.className=i===selected?"active":"";b.textContent=`${d.class}${d.track_id==null?"":" #"+d.track_id} · ${d.confidence.toFixed(2)} · [${d.bbox_xyxy.map(v=>Math.round(v)).join(", ")}]`;b.onclick=()=>{selected=i;draw()};list.append(b)});
document.querySelector("#detail").textContent=selected<0?"Bấm vào một box để xem class, confidence, ID và tọa độ.":(()=>{const d=filtered[selected];return `${d.class}${d.out_of_scope?" (ngoài taxonomy)":""} · confidence ${d.confidence.toFixed(4)} · ID ${d.track_id??"chưa có"} · bbox [${d.bbox_xyxy.map(v=>v.toFixed(1)).join(", ")}]`})();
}
function step(n){let i=Number(frameEl.value)+n;if(i<0)i=video().samples.length-1;if(i>=video().samples.length)i=0;frameEl.value=String(i);loadFrame()}
videoEl.onchange=loadFrames;frameEl.onchange=loadFrame;methodEl.onchange=draw;document.querySelector("#prev").onclick=()=>step(-1);document.querySelector("#next").onclick=()=>step(1);document.querySelector("#confidence").oninput=e=>{document.querySelector("#confValue").textContent=Number(e.target.value).toFixed(2);draw()};document.querySelector("#zoom").oninput=e=>{document.querySelector("#zoomValue").textContent=Number(e.target.value).toFixed(2)+"×";draw()};document.querySelector("#showLabels").onchange=draw;document.querySelector("#showOut").onchange=draw;document.querySelector("#fit").onclick=()=>{document.querySelector("#zoom").value="1";document.querySelector("#zoomValue").textContent="1.00×";draw()};canvas.onclick=e=>{const r=canvas.getBoundingClientRect(),x=(e.clientX-r.left)/displayScale,y=(e.clientY-r.top)/displayScale;let best=-1,area=Infinity;filtered.forEach((d,i)=>{const [x1,y1,x2,y2]=d.bbox_xyxy;if(x>=x1&&x<=x2&&y>=y1&&y<=y2){const a=(x2-x1)*(y2-y1);if(a<area){area=a;best=i}}});selected=best;draw()};window.onkeydown=e=>{if(e.target.matches("input,select"))return;if(e.key==="ArrowRight")step(1);if(e.key==="ArrowLeft")step(-1);if(e.key==="1")methodEl.value="yolo_only",draw();if(e.key==="2")methodEl.value="botsort",draw();if(e.key==="3")methodEl.value="bytetrack",draw()};window.onresize=draw;
loadFrames();
</script></body></html>'''.replace("__EMBEDDED_DATA__", embedded)
    path = preview_root / "index.html"
    path.write_text(html, encoding="utf-8")
    print(f"Wrote interactive viewer for {len(data['videos'])} videos and {sum(len(v['samples']) for v in data['videos'].values())} frames: {path}")
    print(f"Embedded proposal records: {sum(len(s['detections'][m]) for v in data['videos'].values() for s in v['samples'] for m in METHODS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
