"""Render 3-frame source-image sheets for recurring cross-class tracked IDs."""
from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "botsort_by_class_60_repaired_v268"
ROI_PATH = ROOT / "roi_config_v268.json"
DB_PATH = ROOT / "label_editor_v268" / "draft" / "annotations.sqlite3"
PAIR_REPORT = ROOT / "gap_redetection_review" / "roi_cross_class_duplicate_pairs_current_draft.json"
PROJECT_ROOT = ROOT.parents[2]
MANIFEST = ROOT.parents[1] / "data" / "manifest.csv"
OUT_DIR = ROOT / "gap_redetection_review" / "roi_tracked_crossclass_visual_review"
PANEL_W, PANEL_H = 420, 260
COLS, PAIRS_PER_PAGE = 3, 7
COLORS = {"a": (54, 255, 145), "b": (255, 195, 35)}


def load_module():
    spec = importlib.util.spec_from_file_location("roi_current_draft_scan", HERE / "scan_current_draft.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def ffmpeg_extract(ffmpeg: str, video_path: Path, timestamp_ms: float, dst: Path) -> Image.Image:
    timestamp = f"{timestamp_ms / 1000:.6f}"
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", timestamp,
           "-i", str(video_path), "-frames:v", "1", "-update", "1", "-y", str(dst)]
    subprocess.run(cmd, check=True, capture_output=True)
    return Image.open(dst).convert("RGB")


def crop_panel(image: Image.Image, row_a: dict, row_b: dict, frame: int, pair_title: str) -> Image.Image:
    width, height = image.size
    boxes = [row_a["xyxy"], row_b["xyxy"]]
    x1 = min(b[0] for b in boxes); y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes); y2 = max(b[3] for b in boxes)
    pad_x = max(70, (x2 - x1) * 1.15); pad_y = max(70, (y2 - y1) * 1.15)
    left = max(0, int(x1 - pad_x)); top = max(0, int(y1 - pad_y))
    right = min(width, int(x2 + pad_x)); bottom = min(height, int(y2 + pad_y))
    crop = image.crop((left, top, right, bottom))
    scale = min((PANEL_W - 12) / crop.width, (PANEL_H - 42) / crop.height)
    crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (PANEL_W, PANEL_H), (15, 22, 29))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 4), f"{pair_title} · f{frame}", fill=(240, 245, 250))
    ox = (PANEL_W - crop.width) // 2
    oy = 32 + (PANEL_H - 32 - crop.height) // 2
    canvas.paste(crop, (ox, oy))
    for row, key, label in ((row_a, "a", "A"), (row_b, "b", "B")):
        b = row["xyxy"]
        bx1 = ox + round((b[0] - left) * scale); by1 = oy + round((b[1] - top) * scale)
        bx2 = ox + round((b[2] - left) * scale); by2 = oy + round((b[3] - top) * scale)
        color = COLORS[key]
        draw.rectangle((bx1, by1, bx2, by2), outline=color, width=3)
        caption = f"{label}:{row['class']} ID{row['track_id']} c{row.get('conf', 0):.2f}"
        text_w = draw.textbbox((0, 0), caption)[2]
        tx = min(max(0, bx1), PANEL_W - text_w - 4)
        ty = max(32, by1 - 17)
        draw.rectangle((tx, ty, tx + text_w + 4, ty + 16), fill=color)
        draw.text((tx + 2, ty), caption, fill=(0, 0, 0))
    return canvas


def main() -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg not found on PATH")
    module = load_module()
    rois = json.loads(ROI_PATH.read_text(encoding="utf-8-sig"))["videos"]
    pair_report = json.loads(PAIR_REPORT.read_text(encoding="utf-8"))
    pairs = [p for p in pair_report["pairs"] if p["id_a"] != "None" and p["id_b"] != "None"]
    import csv
    with MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
        video_paths = {row["video_id"]: PROJECT_ROOT / Path(row["source_path"]) for row in csv.DictReader(stream)}
    # Re-read source-frame timestamps and active-draft detections.
    import sqlite3
    with sqlite3.connect(DB_PATH) as con:
        patches = {(v, f): json.loads(j) for v, f, j in con.execute(
            "SELECT video_id, frame_index, detections_json FROM frame_patches"
        )}
    source_data = {}
    for path in SOURCE.glob("*.jsonl"):
        video = path.stem
        if video not in rois:
            continue
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream):
                rec = json.loads(line)
                frame = int(rec.get("frame_index", line_no))
                source_data[(video, frame)] = rec

    output_panels = []
    with tempfile.TemporaryDirectory(prefix="roi_tracked_crossclass_") as temp:
        temp = Path(temp)
        for pair_index, pair in enumerate(pairs, 1):
            video, class_a, id_a, class_b, id_b = pair["video"], pair["class_a"], str(pair["id_a"]), pair["class_b"], str(pair["id_b"])
            common_frames = []
            for frame, rec in sorted(source_data.items()):
                if frame[0] != video:
                    continue
                f = frame[1]
                detections = patches.get((video, f), rec.get("detections", []))
                polygons = module.regions_at(rois[video], f)
                a = next((d for d in detections if d.get("class") == class_a and str(d.get("track_id")) == id_a), None)
                b = next((d for d in detections if d.get("class") == class_b and str(d.get("track_id")) == id_b), None)
                if not a or not b:
                    continue
                cx_a, cy_a = (a["xyxy"][0] + a["xyxy"][2]) / 2, (a["xyxy"][1] + a["xyxy"][3]) / 2
                cx_b, cy_b = (b["xyxy"][0] + b["xyxy"][2]) / 2, (b["xyxy"][1] + b["xyxy"][3]) / 2
                if not (any(module.point_inside(cx_a, cy_a, poly) for poly in polygons) and any(module.point_inside(cx_b, cy_b, poly) for poly in polygons)):
                    continue
                common_frames.append((f, a, b, rec))
            if len(common_frames) < 3:
                continue
            indices = sorted(set(round(i * (len(common_frames) - 1) / 2) for i in range(3)))
            pair_title = f"{video} {class_a} ID{id_a} / {class_b} ID{id_b} · IoU {pair['mean_iou']:.2f}"
            for sample_index, index in enumerate(indices):
                frame, row_a, row_b, rec = common_frames[index]
                video_path = video_paths[video]
                timestamp_ms = float(rec["source_pts_ms"])
                image = ffmpeg_extract(ffmpeg, video_path, timestamp_ms, temp / f"pair{pair_index}_sample{sample_index}.png")
                panel = crop_panel(image, row_a, row_b, frame, pair_title)
                output_panels.append((pair_index, panel))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pages = math.ceil(max(1, len(pairs)) / PAIRS_PER_PAGE)
    for page in range(pages):
        start_pair = page * PAIRS_PER_PAGE + 1
        end_pair = min((page + 1) * PAIRS_PER_PAGE, len(pairs))
        selected = [panel for pair_no, panel in output_panels if start_pair <= pair_no <= end_pair]
        canvas = Image.new("RGB", (COLS * PANEL_W, PAIRS_PER_PAGE * PANEL_H), (10, 16, 22))
        for i, panel in enumerate(selected):
            canvas.paste(panel, ((i % COLS) * PANEL_W, (i // COLS) * PANEL_H))
        path = OUT_DIR / f"tracked_crossclass_pairs_page_{page + 1:02d}.jpg"
        canvas.save(path, quality=91)
        print(path, 'panels',len(selected))
    print(f"pairs={len(pairs)} rendered_panels={len(output_panels)}")


if __name__ == "__main__":
    main()
