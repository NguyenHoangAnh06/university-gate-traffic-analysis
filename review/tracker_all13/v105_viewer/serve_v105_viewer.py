from __future__ import annotations

import csv
import json
import mimetypes
import re
import sys
from functools import lru_cache
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
CAMPUS = WORKSPACE / "CampusFlow-MOT"
LABELS = CAMPUS / "review" / "tracker_all13" / "botsort_by_class_60_repaired_v105"
VIDEO_BY_ID: dict[str, dict[str, str]] = {}
with (CAMPUS / "data" / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        VIDEO_BY_ID[row["video_id"]] = row


@lru_cache(maxsize=13)
def line_offsets(video_id: str) -> tuple[int, ...]:
    if video_id not in VIDEO_BY_ID:
        raise KeyError(video_id)
    path = LABELS / f"{video_id}.jsonl"
    offsets: list[int] = []
    with path.open("rb") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            offsets.append(offset)
    return tuple(offsets)


@lru_cache(maxsize=64)
def frame_record(video_id: str, frame_index: int) -> dict:
    offsets = line_offsets(video_id)
    if frame_index < 0 or frame_index >= len(offsets):
        raise IndexError(frame_index)
    with (LABELS / f"{video_id}.jsonl").open("rb") as f:
        f.seek(offsets[frame_index])
        return json.loads(f.readline())


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WORKSPACE), **kwargs)

    def log_message(self, fmt, *args):
        print("[v105-viewer] " + fmt % args, flush=True)

    def send_json(self, value: object, status: int = 200):
        body = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        parts = path.strip("/").split("/")
        try:
            if path == "/api/videos":
                videos = []
                for video_id, row in VIDEO_BY_ID.items():
                    videos.append({
                        "id": video_id,
                        "frames": len(line_offsets(video_id)),
                        "width": int(float(row["width"])),
                        "height": int(float(row["height"])),
                    })
                self.send_json(videos)
                return
            if len(parts) == 4 and parts[0] == "api" and parts[1] == "frame":
                self.send_json(frame_record(parts[2], int(parts[3])))
                return
            if len(parts) == 4 and parts[0] == "api" and parts[1] == "image":
                self.send_still(parts[2], int(parts[3].removesuffix(".jpg")))
                return
            if len(parts) == 2 and parts[0] == "video":
                self.send_video(parts[1])
                return
        except KeyError:
            self.send_error(404, "Unknown video")
            return
        except IndexError:
            self.send_error(404, "Unknown frame")
            return
        except ValueError:
            self.send_error(400, "Invalid frame index")
            return
        super().do_GET()

    def send_still(self, video_id: str, frame_index: int):
        # On-demand SDR still for browsers that cannot decode the source MOV.
        from subprocess import run, PIPE, CalledProcessError, TimeoutExpired

        row = VIDEO_BY_ID.get(video_id)
        if row is None:
            self.send_error(404, "Unknown video")
            return
        record = frame_record(video_id, frame_index)
        pts_ms = float(record.get("source_pts_ms") or record.get("timestamp_ms") or 0)
        source = (WORKSPACE / row["source_path"]).resolve()
        if not source.is_file() or WORKSPACE.resolve() not in source.parents:
            self.send_error(404, "Source video unavailable")
            return
        filters = []
        if row.get("hdr_flag", "").lower() == "true":
            filters = ["zscale=t=linear:npl=100", "tonemap=tonemap=hable", "zscale=t=bt709:p=bt709:m=bt709:r=tv"]
        filters.append("scale='min(1920,iw)':-2")
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{pts_ms/1000:.6f}",
            "-hwaccel", "cuda", "-i", str(source), "-frames:v", "1", "-vf", ",".join(filters),
            "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "3", "pipe:1",
        ]
        try:
            result = run(cmd, stdout=PIPE, stderr=PIPE, check=True, timeout=45)
        except (CalledProcessError, TimeoutExpired, OSError) as exc:
            self.send_error(500, f"Could not extract source frame: {exc}")
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(result.stdout)))
        self.send_header("Cache-Control", "private, max-age=120")
        self.end_headers()
        self.wfile.write(result.stdout)

    def send_video(self, video_id: str, head_only: bool = False):
        row = VIDEO_BY_ID.get(video_id)
        if row is None:
            self.send_error(404, "Unknown video")
            return
        path = (WORKSPACE / row["source_path"]).resolve()
        if not path.is_file() or WORKSPACE.resolve() not in path.parents:
            self.send_error(404, "Source video unavailable")
            return
        size = path.stat().st_size
        start, end, status = 0, size - 1, 200
        range_header = self.headers.get("Range")
        if range_header:
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if not m:
                self.send_error(416, "Invalid byte range")
                return
            if not m.group(1):
                suffix = int(m.group(2) or 0)
                start = max(0, size - suffix)
            else:
                start = int(m.group(1))
                if m.group(2):
                    end = int(m.group(2))
            if start >= size or end < start:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            end = min(end, size - 1)
            status = 206
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head_only:
            return
        with path.open("rb") as f:
            f.seek(start)
            remaining = length
            while remaining:
                chunk = f.read(min(1024 * 256, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_HEAD(self):
        path = urlsplit(self.path).path
        parts = path.strip("/").split("/")
        if len(parts) == 2 and parts[0] == "video":
            try:
                self.send_video(parts[1], head_only=True)
            except KeyError:
                self.send_error(404, "Unknown video")
            return
        super().do_HEAD()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"V105 viewer: http://127.0.0.1:{port}/CampusFlow-MOT/review/tracker_all13/v105_viewer/index.html", flush=True)
    print("Stop with Ctrl+C in the server terminal.", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
