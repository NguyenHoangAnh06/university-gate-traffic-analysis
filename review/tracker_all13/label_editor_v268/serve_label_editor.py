from __future__ import annotations

import csv
import json
import math
import mimetypes
import re
import sqlite3
import sys
import tempfile
import shutil
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
CAMPUS = WORKSPACE / "CampusFlow-MOT"
LABEL_ROOT = CAMPUS / "review" / "tracker_all13"
SOURCE_VERSION = 268
SOURCE = LABEL_ROOT / f"botsort_by_class_60_repaired_v{SOURCE_VERSION}"
DRAFT_DIR = HERE / "draft"
DB_PATH = DRAFT_DIR / "annotations.sqlite3"
ROI_CONFIG = LABEL_ROOT / f"roi_config_v{SOURCE_VERSION}.json"
CLASSES = {"person", "motorcycle", "bicycle", "car", "bus", "truck"}
VIDEO_BY_ID: dict[str, dict[str, str]] = {}
with (CAMPUS / "data" / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        VIDEO_BY_ID[row["video_id"]] = row

integrity = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8-sig"))
if integrity.get("status") != "passed" or integrity.get("version") != SOURCE_VERSION:
    raise RuntimeError("V268 source labels failed their saved integrity audit")

DRAFT_DIR.mkdir(parents=True, exist_ok=True)

@contextmanager
def db():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE IF NOT EXISTS frame_patches (video_id TEXT NOT NULL, frame_index INTEGER NOT NULL, detections_json TEXT NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY(video_id, frame_index))")
        conn.commit()
        yield conn
    finally:
        conn.close()


def offsets(video_id: str) -> tuple[int, ...]:
    if video_id not in VIDEO_BY_ID:
        raise KeyError(video_id)
    path = SOURCE / f"{video_id}.jsonl"
    found: list[int] = []
    with path.open("rb") as stream:
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line:
                break
            found.append(position)
    return tuple(found)


@lru_cache(maxsize=13)
def line_offsets(video_id: str) -> tuple[int, ...]:
    return offsets(video_id)


def source_record(video_id: str, frame_index: int) -> dict:
    places = line_offsets(video_id)
    if frame_index < 0 or frame_index >= len(places):
        raise IndexError(frame_index)
    with (SOURCE / f"{video_id}.jsonl").open("rb") as stream:
        stream.seek(places[frame_index])
        return json.loads(stream.readline())


def saved_patch(video_id: str, frame_index: int):
    with db() as conn:
        row = conn.execute("SELECT detections_json, updated_at FROM frame_patches WHERE video_id=? AND frame_index=?", (video_id, frame_index)).fetchone()
    return row


def get_frame(video_id: str, frame_index: int) -> dict:
    record = source_record(video_id, frame_index)
    patch = saved_patch(video_id, frame_index)
    if patch:
        record["detections"] = json.loads(patch[0])
        record["_draft_saved"] = True
        record["_draft_updated_at"] = patch[1]
    else:
        record["_draft_saved"] = False
    return record


def frame_image(video_id: str, frame_index: int) -> bytes:
    from subprocess import run, PIPE
    if video_id not in VIDEO_BY_ID:
        raise KeyError(video_id)
    row = VIDEO_BY_ID[video_id]
    record = source_record(video_id, frame_index)
    source = (WORKSPACE / row["source_path"]).resolve()
    if not source.is_file() or WORKSPACE.resolve() not in source.parents:
        raise FileNotFoundError("Source video unavailable")
    pts_ms = float(record.get("source_pts_ms") or record.get("timestamp_ms") or 0)
    vf: list[str] = []
    if row.get("hdr_flag", "").lower() == "true":
        vf.extend(["zscale=t=linear:npl=100", "tonemap=tonemap=hable", "zscale=t=bt709:p=bt709:m=bt709:r=tv"])
    vf.append("scale='min(1920,iw)':-2")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{pts_ms / 1000:.6f}", "-i", str(source), "-frames:v", "1", "-vf", ",".join(vf), "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "3", "pipe:1"]
    result = run(cmd, stdout=PIPE, stderr=PIPE, timeout=60)
    if result.returncode != 0 or not result.stdout:
        raise RuntimeError(result.stderr.decode("utf-8", "replace")[-1000:] or "Frame extraction failed")
    return result.stdout


@lru_cache(maxsize=20)
def cached_frame_image(video_id: str, frame_index: int) -> bytes:
    return frame_image(video_id, frame_index)


def validate_detections(video_id: str, detections: object) -> list[dict]:
    if video_id not in VIDEO_BY_ID:
        raise KeyError(video_id)
    if not isinstance(detections, list) or len(detections) > 5000:
        raise ValueError("detections must be a list with at most 5,000 boxes")
    width, height = int(float(VIDEO_BY_ID[video_id]["width"])), int(float(VIDEO_BY_ID[video_id]["height"]))
    clean: list[dict] = []
    for index, item in enumerate(detections):
        if not isinstance(item, dict):
            raise ValueError(f"box {index}: expected an object")
        label = item.get("class")
        if label not in CLASSES:
            raise ValueError(f"box {index}: unknown class {label!r}")
        coords = item.get("xyxy")
        if not isinstance(coords, list) or len(coords) != 4:
            raise ValueError(f"box {index}: xyxy must contain four coordinates")
        try:
            coords = [float(v) for v in coords]
        except (TypeError, ValueError):
            raise ValueError(f"box {index}: invalid coordinates")
        if not all(math.isfinite(v) for v in coords):
            raise ValueError(f"box {index}: coordinates must be finite")
        x1, y1, x2, y2 = coords
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"box {index}: box must stay inside the {width}x{height} image")
        item["xyxy"] = coords
        if item.get("track_id") in ("", None):
            item["track_id"] = None
        else:
            try:
                raw_id = float(item["track_id"])
            except (TypeError, ValueError):
                raise ValueError(f"box {index}: ID must be an integer or blank")
            if not math.isfinite(raw_id) or raw_id != int(raw_id):
                raise ValueError(f"box {index}: ID must be a whole number")
            item["track_id"] = int(raw_id)
            if item["track_id"] < 0:
                raise ValueError(f"box {index}: ID cannot be negative")
        try:
            conf = float(item.get("conf", 1.0))
        except (TypeError, ValueError):
            raise ValueError(f"box {index}: invalid confidence")
        if not math.isfinite(conf) or not 0 <= conf <= 1:
            raise ValueError(f"box {index}: confidence must be between 0 and 1")
        item["conf"] = conf
        clean.append(item)
    return clean


def load_roi_config() -> dict:
    if ROI_CONFIG.exists():
        value = json.loads(ROI_CONFIG.read_text(encoding="utf-8-sig"))
        if isinstance(value, dict) and isinstance(value.get("videos"), dict):
            return value
    return {"source_version": SOURCE_VERSION, "coordinate_system": "pixels at source image resolution", "videos": {}}


def save_roi_config(video_id: str, roi: object) -> dict:
    if video_id not in VIDEO_BY_ID:
        raise KeyError(video_id)
    config = load_roi_config()
    if roi is None:
        config["videos"].pop(video_id, None)
    elif isinstance(roi, dict):
        polygons = roi["polygons"]
        width, height = (int(float(VIDEO_BY_ID[video_id][key])) for key in ("width", "height"))
        if not isinstance(polygons, list) or len(polygons) > 50:
            raise ValueError("Expected up to 50 polygons")
        clean = []
        for polygon in polygons:
            if not isinstance(polygon, list) or not 3 <= len(polygon) <= 200:
                raise ValueError("Each polygon needs 3 to 200 vertices")
            points = []
            for point in polygon:
                if not isinstance(point, list) or len(point) != 2:
                    raise ValueError("Invalid vertex")
                x, y = map(float, point)
                if not (0 <= x <= width and 0 <= y <= height):
                    raise ValueError("Vertex outside image")
                points.append([x, y])
            if abs(sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(points,points[1:]+points[:1]))) < 2:
                raise ValueError("Polygon has no usable area")
            clean.append(points)
        start = roi.get("start_frame", 0)
        if type(start) is not int or not 0 <= start < len(line_offsets(video_id)):
            raise ValueError("Invalid ROI start frame")
        previous = config["videos"].get(video_id, {})
        segments = previous.get("segments")
        if segments is None:
            old_polygons = previous.get("polygons", [])
            if "xyxy" in previous:
                a, b, c, d = previous["xyxy"]
                old_polygons = [[[a, b], [c, b], [c, d], [a, d]]]
            segments = [{"start_frame": 0, "polygons": old_polygons}]
        segments = [segment for segment in segments if segment["start_frame"] < start]
        segments.append({"start_frame": start, "polygons": clean})
        config["videos"][video_id] = {"segments": segments}
    else:
        if not isinstance(roi, list) or len(roi) != 4:
            raise ValueError("ROI must contain x1, y1, x2, y2")
        try:
            coords = [float(v) for v in roi]
        except (TypeError, ValueError):
            raise ValueError("ROI coordinates must be numbers")
        width = int(float(VIDEO_BY_ID[video_id]["width"]))
        height = int(float(VIDEO_BY_ID[video_id]["height"]))
        x1, y1, x2, y2 = coords
        if not all(math.isfinite(v) for v in coords) or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"ROI must be inside the {width}x{height} image")
        config["videos"][video_id] = {"xyxy": coords, "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    config["source_version"] = SOURCE_VERSION
    config["coordinate_system"] = "pixels at source image resolution"
    temp = ROI_CONFIG.with_suffix(".json.tmp")
    temp.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(ROI_CONFIG)
    return config


def remap_track(video_id: str, old_id: int, new_id: int) -> dict:
    if video_id not in VIDEO_BY_ID:
        raise KeyError(video_id)
    if old_id < 0 or new_id < 0 or old_id == new_id:
        raise ValueError("Track IDs must be different non-negative integers")
    with db() as conn:
        existing = {int(frame): json.loads(payload) for frame, payload in conn.execute("SELECT frame_index,detections_json FROM frame_patches WHERE video_id=?", (video_id,))}
        conn.commit()
    updates: dict[int, list[dict]] = {}
    collisions: list[int] = []
    changed_rows = 0
    with (SOURCE / f"{video_id}.jsonl").open(encoding="utf-8") as stream:
        for frame_index, line in enumerate(stream):
            record = json.loads(line)
            detections = existing.get(frame_index, record.get("detections", []))
            old_rows = [d for d in detections if d.get("track_id") == old_id]
            if not old_rows:
                continue
            if any(d.get("track_id") == new_id for d in detections):
                collisions.append(frame_index)
                continue
            updated = json.loads(json.dumps(detections))
            for detection in updated:
                if detection.get("track_id") == old_id:
                    detection["track_id"] = new_id
                    changed_rows += 1
            updates[frame_index] = updated
    if collisions:
        return {"remapped": False, "collision_frames": collisions[:100], "collision_count": len(collisions), "changed_frames": 0, "changed_rows": 0}
    if changed_rows == 0:
        raise ValueError(f"Track ID {old_id} was not found in {video_id}")
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with db() as conn:
        conn.executemany("INSERT INTO frame_patches(video_id,frame_index,detections_json,updated_at) VALUES(?,?,?,?) ON CONFLICT(video_id,frame_index) DO UPDATE SET detections_json=excluded.detections_json, updated_at=excluded.updated_at", [(video_id, frame, json.dumps(detections, ensure_ascii=False, separators=(",", ":")), stamp) for frame, detections in updates.items()])
        conn.commit()
    return {"remapped": True, "video": video_id, "from_id": old_id, "to_id": new_id, "changed_frames": len(updates), "changed_rows": changed_rows}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(HERE), **kwargs)

    def log_message(self, fmt, *args):
        print("[label-editor-v268] " + fmt % args, flush=True)

    def send_json(self, value: object, status: int = 200):
        body = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_body(self) -> dict:
        size = int(self.headers.get("Content-Length", "0"))
        if size <= 0 or size > 5_000_000:
            raise ValueError("Request body must be between 1 byte and 5 MB")
        payload = json.loads(self.rfile.read(size))
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object")
        return payload

    def do_GET(self):
        path = urlsplit(self.path).path
        parts = path.strip("/").split("/")
        try:
            if path == "/api/videos":
                videos = []
                for video_id, row in VIDEO_BY_ID.items():
                    videos.append({"id": video_id, "frames": len(line_offsets(video_id)), "width": int(float(row["width"])), "height": int(float(row["height"]))})
                self.send_json(videos)
                return
            if path == "/api/roi":
                self.send_json(load_roi_config())
                return
            if path == "/api/draft/status":
                with db() as conn:
                    total = conn.execute("SELECT COUNT(*) FROM frame_patches").fetchone()[0]
                    per_video = dict(conn.execute("SELECT video_id, COUNT(*) FROM frame_patches GROUP BY video_id").fetchall())
                self.send_json({"source_version": SOURCE_VERSION, "patched_frames": total, "per_video": per_video, "export_versions": [p.name for p in LABEL_ROOT.glob("botsort_by_class_60_repaired_v*_manual") if p.is_dir()]})
                return
            if len(parts) == 4 and parts[:2] == ["api", "frame"]:
                self.send_json(get_frame(parts[2], int(parts[3])))
                return
            if len(parts) == 4 and parts[:2] == ["api", "image"]:
                data = cached_frame_image(parts[2], int(parts[3].removesuffix(".jpg")))
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "private, max-age=3600")
                self.end_headers()
                self.wfile.write(data)
                return
            if path == "/" or path == "/index.html":
                self.path = "/index.html"
        except KeyError:
            self.send_error(404, "Unknown video")
            return
        except IndexError:
            self.send_error(404, "Unknown frame")
            return
        except (ValueError, json.JSONDecodeError) as exc:
            self.send_error(400, str(exc))
            return
        except Exception as exc:
            self.send_error(500, str(exc))
            return
        super().do_GET()

    def do_POST(self):
        parts = urlsplit(self.path).path.strip("/").split("/")
        try:
            body = self.read_body()
            if len(parts) == 4 and parts[:2] == ["api", "frame"]:
                video_id, frame_index = parts[2], int(parts[3])
                count = len(line_offsets(video_id))
                if frame_index < 0 or frame_index >= count:
                    self.send_error(404, "Unknown frame")
                    return
                if body.get("reset") is True:
                    with db() as conn:
                        conn.execute("DELETE FROM frame_patches WHERE video_id=? AND frame_index=?", (video_id, frame_index))
                        conn.commit()
                    self.send_json({"saved": False, "reset": True, "video": video_id, "frame": frame_index})
                    return
                detections = validate_detections(video_id, body.get("detections"))
                stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
                serialized = json.dumps(detections, ensure_ascii=False, separators=(",", ":"))
                with db() as conn:
                    conn.execute("INSERT INTO frame_patches(video_id,frame_index,detections_json,updated_at) VALUES(?,?,?,?) ON CONFLICT(video_id,frame_index) DO UPDATE SET detections_json=excluded.detections_json, updated_at=excluded.updated_at", (video_id, frame_index, serialized, stamp))
                    conn.commit()
                self.send_json({"saved": True, "video": video_id, "frame": frame_index, "boxes": len(detections), "updated_at": stamp})
                return
            if len(parts) == 3 and parts[:2] == ["api", "roi"]:
                self.send_json(save_roi_config(parts[2], None if body.get("reset") is True else {"polygons": body["polygons"], "start_frame": body.get("start_frame", 0)} if "polygons" in body else body.get("xyxy")))
                return
            if len(parts) == 4 and parts[:2] == ["api", "track"] and parts[3] == "remap":
                video_id = parts[2]
                try:
                    old_id, new_id = int(body.get("old_id")), int(body.get("new_id"))
                except (TypeError, ValueError):
                    raise ValueError("Track IDs must be integers")
                self.send_json(remap_track(video_id, old_id, new_id))
                return
            if parts == ["api", "export"]:
                if body.get("confirm") is not True:
                    self.send_error(400, "Set confirm=true to create a new manual label version")
                    return
                self.send_json(self.export_patches())
                return
            self.send_error(404, "Unknown API route")
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            self.send_error(400, str(exc))
        except FileExistsError as exc:
            self.send_error(409, str(exc))
        except Exception as exc:
            self.send_error(500, str(exc))

    def export_patches(self) -> dict:
        with db() as conn:
            patches = {(video_id, int(frame_index)): json.loads(data) for video_id, frame_index, data in conn.execute("SELECT video_id,frame_index,detections_json FROM frame_patches")}
        if not patches:
            raise ValueError("There are no saved frame edits to export")
        next_version = 269
        while (LABEL_ROOT / f"botsort_by_class_60_repaired_v{next_version}_manual").exists():
            next_version += 1
        output = LABEL_ROOT / f"botsort_by_class_60_repaired_v{next_version}_manual"
        temp = Path(tempfile.mkdtemp(prefix=f".v{next_version}_manual_build_", dir=LABEL_ROOT))
        frame_count = box_count_in = box_count_out = patched = 0
        try:
            source_files = sorted(SOURCE.glob("*.jsonl"))
            if len(source_files) != len(VIDEO_BY_ID):
                raise ValueError(f"Expected {len(VIDEO_BY_ID)} source label files; found {len(source_files)}")
            for source_path in source_files:
                video_id = source_path.stem
                destination = temp / source_path.name
                with source_path.open(encoding="utf-8") as source_stream, destination.open("w", encoding="utf-8", newline="\n") as out_stream:
                    for frame_index, line in enumerate(source_stream):
                        record = json.loads(line)
                        if int(record.get("canonical_frame_index", -1)) != frame_index:
                            raise ValueError(f"Noncanonical frame at {video_id}:{frame_index}")
                        frame_count += 1
                        box_count_in += len(record.get("detections", []))
                        key = (video_id, frame_index)
                        if key in patches:
                            record["detections"] = validate_detections(video_id, patches[key])
                            patched += 1
                        box_count_out += len(record.get("detections", []))
                        out_stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            if frame_count != int(integrity.get("counts", {}).get("frames", -1)):
                raise ValueError(f"Frame count mismatch: {frame_count}")
            # Verify that each exported frame can be reconstructed from V268 plus its saved patch.
            checked = 0
            for source_path in sorted(SOURCE.glob("*.jsonl")):
                exported_path = temp / source_path.name
                with source_path.open(encoding="utf-8") as before, exported_path.open(encoding="utf-8") as after:
                    for frame_index, (old_line, new_line) in enumerate(zip(before, after)):
                        expected = json.loads(old_line)
                        if (source_path.stem, frame_index) in patches:
                            expected["detections"] = validate_detections(source_path.stem, patches[(source_path.stem, frame_index)])
                        if expected != json.loads(new_line):
                            raise ValueError(f"Export reconstruction mismatch at {source_path.stem}:{frame_index}")
                        checked += 1
            if checked != frame_count:
                raise ValueError(f"Reconstructed {checked} / {frame_count} frames")
            audit = {
                "status": "passed", "version": next_version, "parent_version": SOURCE_VERSION,
                "counts": {"videos": len(VIDEO_BY_ID), "frames": frame_count, "input_boxes": box_count_in, "output_boxes": box_count_out, "patched_frames": patched},
                "independent_reconstruction": {"status": "passed", "frames_checked": checked},
                "source": SOURCE.name, "edit_store": str(DB_PATH.relative_to(CAMPUS)),
                "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "notes": "Manual review proposal; V268 source remains unchanged and this is not ground truth."
            }
            (temp / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            (temp / "manual_edit_manifest.json").write_text(json.dumps({"source_version": SOURCE_VERSION, "patched_frames": sorted([{"video": v, "frame": f} for v, f in patches], key=lambda x: (x["video"], x["frame"])), "integrity": "all exported frames reconstructed from source plus saved patches"}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            if output.exists():
                raise FileExistsError(output)
            temp.rename(output)
            return {"status": "passed", "version": next_version, "output": str(output.relative_to(CAMPUS)), "frames": frame_count, "patched_frames": patched, "boxes": box_count_out, "integrity": "passed"}
        except Exception:
            resolved_root, resolved_temp = LABEL_ROOT.resolve(), temp.resolve()
            if resolved_temp.parent == resolved_root and resolved_temp.exists():
                shutil.rmtree(resolved_temp)
            raise


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8806
    print(f"Manual label editor: http://127.0.0.1:{port}/", flush=True)
    print(f"Source: V{SOURCE_VERSION}; drafts saved in {DB_PATH}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
