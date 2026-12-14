"""Local CampusFlow video analysis dashboard."""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from flask import Flask, abort, jsonify, request, send_file
from rider_fusion import fuse

ROOT = Path(__file__).resolve().parents[1]
TRACKING = ROOT / "reports/tracking"
DATA = ROOT / "data/final_v268_truck_bus_reviewed_25"
sys.path.insert(0, str(ROOT / "scripts"))
from count_tracking_crossings import crossings

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 1024**3
JOBS = {}
POOL = ThreadPoolExecutor(max_workers=1)
SAMPLE_LINES = {"hust_002": [1100, 650, 1100, 930]}


def sample_catalog():
    clips = json.loads((TRACKING / "detect_final/per_video.json").read_bytes())
    return [
        {"id": clip["video"], "lighting": clip["lighting"], "frames": clip["frames"],
         "line": SAMPLE_LINES.get(clip["video"])}
        for clip in clips
        if (DATA / "frames" / clip["video"] / "000000.jpg").is_file()
        and (TRACKING / "baselines/botsort" / f"{clip['video']}.jsonl").is_file()
    ]


def update(job, stage, done=0, total=None):
    job.update(stage=stage, done=done, total=total, updated=datetime.now().astimezone().isoformat())
    path = job["folder"] / "PROGRESS.md"
    path.write_text(f"# Demo · {job['name']}\n\n{stage} · {done}/{total if total is not None else '?'}\n"
                    f"\n{job['updated']}\n", encoding="utf-8")


def ffmpeg(args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "2", *args], check=True,
                   capture_output=True, text=True)


def process(job):
    try:
        folder = job["folder"]
        video = folder / "video.mp4"
        if job["sample"]:
            clip = job["sample"]
            tracks = TRACKING / "baselines/botsort" / f"{clip}.jsonl"
            frames = DATA / "frames" / clip
            update(job, "Đang chuẩn bị video từ frame benchmark")
            count = sum(1 for _ in frames.glob("*.jpg"))
            ffmpeg(["-framerate", "10", "-i", str(frames / "%06d.jpg"), "-frames:v", str(count),
                    "-an", "-c:v", "libx264", "-threads", "2", "-preset", "ultrafast", "-crf", "22",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-y", str(video)])
        else:
            update(job, "Đang chuẩn hóa video về 10 FPS")
            ffmpeg(["-i", str(folder / "source"), "-map", "0:v:0", "-an", "-vf",
                    "fps=10,scale='min(1920,iw)':-2,pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                    "-threads", "2", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", "-y", str(video)])
            from inference import analyze

            tracks = folder / "tracks.jsonl"
            analyze(video, tracks, job["device"], lambda stage, done, total: update(job, stage, done, total))
        with tracks.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        if not rows or any(row["frame_idx"] != i for i, row in enumerate(rows)):
            raise ValueError("Thiếu frame hoặc thứ tự frame không hợp lệ")
        update(job, "Đang ghép người ngồi trên xe máy", len(rows), len(rows))
        combined = folder / "tracks_with_riders.jsonl"
        with combined.open("w", encoding="utf-8") as stream:
            for row in fuse(rows):
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        job.update(tracks=tracks, combined=combined, fps=10, frames=len(rows))
        update(job, "Hoàn tất", len(rows), len(rows))
    except Exception as error:
        job["error"] = (getattr(error, "stderr", None) or str(error))[-900:]
        update(job, "Lỗi xử lý")


def enqueue(name, sample=None, device="cpu"):
    key = uuid4().hex
    folder = TRACKING / "demo_runs" / key
    folder.mkdir(parents=True)
    job = dict(id=key, name=name, folder=folder, device=device, sample=sample)
    JOBS[key] = job
    update(job, "Đang chờ xử lý")
    return job


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/benchmark")
def benchmark():
    def read(path):
        return json.loads(path.read_text(encoding="utf-8-sig"))

    def records(path):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))

    detector = read(TRACKING / "detect_final/results.json")
    clip_scores = read(TRACKING / "detect_final/per_video.json")
    ap_path = TRACKING / "detect_final/final_retained_ap.json"
    ap = read(ap_path) if ap_path.exists() else None
    if ap:
        detector["all"].update(ap["all"])
        for label, metrics in detector["by_class"].items():
            metrics.update(ap["by_class"][label])
        for clip in clip_scores:
            clip["metrics"].update(ap["by_clip"][clip["video"]])
    detector_timing = ROOT / "reports/finetune_bdd_pilot/micro_f1/v2/campusflow_context_run/per_video.json"
    timing = {row["video"]: row for row in read(detector_timing)}
    detector["all"]["fps"] = sum(row["frames"] for row in timing.values()) / sum(row["seconds"] for row in timing.values())
    for clip in clip_scores:
        row = timing[clip["video"]]
        if row["frames"] != clip["frames"]:
            raise ValueError(f"Timing frame count mismatch at {clip['video']}")
        clip["metrics"]["fps"] = row["frames"] / row["seconds"]
    tracking = read(TRACKING / "FINAL_COMPARISON.json")
    source = ROOT / "reports/finetune_bdd_pilot/campusflow_final_predictions"
    detector_runs = []
    for run, label in (("a0", "YOLO26m COCO 960"), ("b1", "YOLO26m · BDD100K"), ("b2", "YOLO26m · BDD100K + VisDrone")):
        folder = source / f"{run}_960_exploratory"
        rows = [r for r in records(folder / "operating_metrics.csv") if r["group"] == "all"]
        tp, fp, fn = (sum(int(r[k]) for r in rows) for k in ("tp", "fp", "fn"))
        if tp + fn != detector["all"]["tp"] + detector["all"]["fn"]:
            raise ValueError(f"Detection reference coverage differs for {run}")
        ap = read(folder / "average_precision.json")["all"]
        detector_runs.append(dict(label=label, precision=tp/(tp+fp), recall=tp/(tp+fn),
                                  f1=2*tp/(2*tp+fp+fn), map50=ap["map50"], map50_95=ap["map50_95"]))
    detector_runs.append(dict(label="YOLO26x V2 + hậu xử lý", **detector["all"]))
    methods = {name: {k: row[k] for k in ("IDF1", "HOTA", "AssA", "MOTA", "IDSW")}
               for name, row in tracking["methods"].items()}
    optional = read(TRACKING / "tracktrack_optional/common_metrics.json")
    if set(optional["clips"]) == set(tracking["clips"]):
        methods["tracktrack"] = optional["overall"]
    runtime = read(TRACKING / "runtime.json")["methods"]
    clip_tracking = records(TRACKING / "metrics_by_clip.csv")
    for name, timing_row in runtime.items():
        methods[name]["fps"] = timing_row["fps"]
    for row in clip_tracking:
        row["fps"] = runtime.get(row["method"], {}).get("fps_by_clip", {}).get(row["clip"])
    measured_path = TRACKING / "end_to_end_replay/TIMING.json"
    end_to_end = read(measured_path) if measured_path.exists() else None
    return jsonify(detector=detector, detector_runs=detector_runs, clips=clip_scores, end_to_end=end_to_end,
                   tracker_methods=methods, tracking_classes=records(TRACKING / "metrics_by_class.csv"),
                   tracking_clips=clip_tracking)


@app.get("/api/samples")
def samples():
    return jsonify(sample_catalog())


@app.post("/api/jobs")
def create():
    sample = request.form.get("sample")
    device = request.form.get("device", "cpu")
    if sample:
        if sample not in {clip["id"] for clip in sample_catalog()}:
            abort(400, "Video mẫu không hợp lệ")
        existing = next((j for j in JOBS.values() if j["sample"] == sample and not j.get("error")), None)
        if existing:
            return jsonify(id=existing["id"])
        job = enqueue(sample.upper(), sample)
    else:
        video = request.files.get("video")
        if not video or not video.filename or device not in {"cpu", "0"}:
            abort(400, "Chọn video và thiết bị hợp lệ")
        job = enqueue(Path(video.filename).name, device=device)
        video.save(job["folder"] / "source")
    POOL.submit(process, job)
    return jsonify(id=job["id"])


def get_job(key, ready=False):
    job = JOBS.get(key)
    if not job:
        abort(404)
    if ready and job["stage"] != "Hoàn tất":
        abort(409)
    return job


@app.get("/api/jobs/<key>")
def status(key):
    job = get_job(key)
    fields = ("id", "name", "stage", "done", "total", "updated", "error", "fps", "frames", "sample", "device")
    return jsonify(**{field: job.get(field) for field in fields}, line=SAMPLE_LINES.get(job["sample"]))


@app.get("/api/session")
def session_jobs():
    return jsonify([{field: item.get(field) for field in ("id", "name", "stage", "frames")}
                    for item in list(JOBS.values())[-12:][::-1]])


@app.get("/api/jobs/<key>/video")
def video(key):
    return send_file(get_job(key, True)["folder"] / "video.mp4", mimetype="video/mp4", conditional=True)


@app.get("/api/jobs/<key>/tracks")
def tracks(key):
    job = get_job(key, True)
    return send_file(job["combined" if request.args.get("riders") == "1" else "tracks"],
                     mimetype="application/x-ndjson", conditional=True)


@app.post("/api/jobs/<key>/events")
def events(key):
    job = get_job(key, True)
    body = request.get_json()
    line = body.get("line") if isinstance(body, dict) else None
    if not isinstance(line, list) or len(line) != 4 or any(type(v) not in (float, int) or not 0 <= v <= 16384 for v in line):
        abort(400, "Vạch đếm không hợp lệ")
    if line[:2] == line[2:]:
        abort(400, "Hai đầu vạch phải khác nhau")
    marks = body.get("keyframes", [])
    if not isinstance(marks, list) or len(marks) > job["frames"]:
        abort(400, "Mốc vạch không hợp lệ")
    previous = -1
    for mark in marks:
        if not isinstance(mark, dict):
            abort(400, "Mốc vạch không hợp lệ")
        frame, coords = mark.get("frame"), mark.get("line")
        if (type(frame) is not int or not previous < frame < job["frames"]
                or not isinstance(coords, list) or len(coords) != 4 or coords[:2] == coords[2:]
                or any(type(v) not in (float,int) or not -16384 <= v <= 16384 for v in coords)):
            abort(400, "Mốc vạch không hợp lệ")
        previous = frame
    source = job["combined"] if body.get("riders") is True else job["tracks"]
    with source.open(encoding="utf-8") as stream:
        rows = crossings(map(json.loads, stream), line, margin=8, max_gap=10, keyframes=marks)
        return jsonify(sorted(rows, key=lambda row: row["frame"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8810)
    args = parser.parse_args()
    if not shutil.which("ffmpeg"):
        parser.error("Cần FFmpeg trong PATH")
    app.run(host="127.0.0.1", port=args.port, threaded=True)
