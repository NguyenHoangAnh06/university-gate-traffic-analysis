"""Shared exact-frame video preparation and Gold-freeze gate for proposals."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class VideoInput:
    video_id: str
    segment_id: str | None
    video_path: Path
    mappings: list[dict[str, str]]
    sampling_fps: float
    mapping_path: Path
    mapping_sha256: str


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verify_frozen_pilot(project_dir: Path) -> None:
    validation = subprocess.run(
        [
            sys.executable,
            str(project_dir / "scripts/08_validate_gt.py"),
            "--require-verified",
            "--check-images",
        ],
        cwd=project_dir,
        text=True,
        capture_output=True,
    )
    if validation.stdout:
        print(validation.stdout, end="")
    if validation.stderr:
        print(validation.stderr, file=sys.stderr, end="")
    if validation.returncode:
        raise RuntimeError(
            "Proposal generation is locked until all five blind Gold exports pass "
            "scripts/08_validate_gt.py --require-verified --check-images"
        )


def _probe_frame_count(ffprobe: str, video_path: Path) -> int:
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames", "-of", "json", str(video_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    streams = json.loads(result.stdout).get("streams", [])
    if not streams or not streams[0].get("nb_read_frames"):
        raise RuntimeError(f"ffprobe did not report a video frame count for {video_path}")
    return int(streams[0]["nb_read_frames"])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_video_inputs(
    project_dir: Path,
    scope: str,
    ffmpeg: str,
    ffprobe: str,
    temp_root: Path,
    fps: float | None = None,
    mapping_label: str | None = None,
) -> list[VideoInput]:
    """Return pilot clips or FFmpeg-sampled full videos with their source maps."""
    if scope == "pilot":
        mappings = read_csv(project_dir / "data/gold_frame_mapping.csv")
        segments = read_csv(project_dir / "data/gold_segments.csv")
        result: list[VideoInput] = []
        for segment in segments:
            segment_id = segment["segment_id"]
            segment_fps = float(segment["benchmark_fps"])
            if not math.isfinite(segment_fps) or segment_fps <= 0:
                raise RuntimeError(f"Invalid pilot sampling FPS for {segment_id}: {segment['benchmark_fps']!r}")
            if fps is not None and not math.isclose(fps, segment_fps, rel_tol=0.0, abs_tol=1e-9):
                raise RuntimeError(f"Requested FPS {fps:g} does not match pilot mapping FPS {segment_fps:g} for {segment_id}")
            rows = sorted(
                (row for row in mappings if row["segment_id"] == segment_id),
                key=lambda row: int(row["clip_frame_idx"]),
            )
            clip_path = project_dir / "review/cvat_import" / f"{segment_id}.mp4"
            if not clip_path.is_file():
                raise RuntimeError(f"Missing blind pilot clip {clip_path}")
            expected_count = round((int(segment["end_ms"]) - int(segment["start_ms"])) * segment_fps / 1000)
            if len(rows) != expected_count:
                raise RuntimeError(f"Unexpected frame-map length for {segment_id}: {len(rows)}")
            if _probe_frame_count(ffprobe, clip_path) != len(rows):
                raise RuntimeError(f"Pilot clip frame count differs from mapping for {segment_id}")
            mapping_path = project_dir / "data/gold_frame_mapping.csv"
            result.append(
                VideoInput(
                    segment["video_id"], segment_id, clip_path, rows, segment_fps,
                    mapping_path, _sha256(mapping_path),
                )
            )
        return result

    if scope != "full":
        raise ValueError(f"Unsupported scope {scope!r}; expected 'pilot' or 'full'")

    manifest = read_csv(project_dir / "data/manifest.csv")
    if fps is None or not math.isfinite(fps) or fps <= 0:
        raise RuntimeError("Full-video proposal generation requires an explicit positive --fps")
    if not mapping_label or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", mapping_label):
        raise RuntimeError("Full-video proposal generation requires a safe --mapping-label")
    workspace_root = project_dir.parent
    result = []
    for video in manifest:
        video_id = video["video_id"]
        mapping_path = project_dir / "data/frame_mapping_sampled" / mapping_label / f"{video_id}.csv"
        rows = sorted(read_csv(mapping_path), key=lambda row: int(row["canonical_frame_index"]))
        if not rows or [int(row["canonical_frame_index"]) for row in rows] != list(range(len(rows))):
            raise RuntimeError(f"Missing or non-contiguous candidate frame map for {video_id}")
        for row in rows:
            expected_timestamp = int(row["canonical_frame_index"]) * 1000 / fps
            if abs(float(row["timestamp_ms"]) - expected_timestamp) > 0.01:
                raise RuntimeError(
                    f"Frame map {mapping_path} does not match requested {fps:g} FPS at frame {row['canonical_frame_index']}"
                )
        source_path = workspace_root / Path(video["source_path"])
        if not source_path.is_file():
            raise RuntimeError(f"Source video is missing: {source_path}")

        filters = [f"fps={fps:g}:round=up:start_time=0"]
        is_hdr = video.get("hdr_flag", "").lower() == "true"
        if is_hdr:
            filters.extend(
                [
                    "zscale=t=linear:npl=100",
                    "tonemap=tonemap=hable",
                    "zscale=t=bt709:p=bt709:m=bt709:r=tv",
                ]
            )
        filters.extend([f"setpts=N/({fps:g}*TB)", "format=yuv420p"])
        sampled_path = temp_root / f"{video_id}.mp4"
        sampled_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source_path),
            "-vf",
            ",".join(filters),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
        ]
        if is_hdr:
            command.extend(["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"])
        command.extend(["-movflags", "+faststart", str(sampled_path)])
        subprocess.run(command, check=True)
        decoded_count = _probe_frame_count(ffprobe, sampled_path)
        if decoded_count != len(rows):
            raise RuntimeError(
                f"FFmpeg sampled {decoded_count} frames for {video_id}, but candidate mapping has {len(rows)}"
            )
        result.append(VideoInput(video_id, None, sampled_path, rows, fps, mapping_path, _sha256(mapping_path)))
    return result


def source_mapping(video_input: VideoInput, position: int) -> dict[str, Any]:
    if not 0 <= position < len(video_input.mappings):
        raise IndexError(f"Inference frame {position} is outside map for {video_input.video_id}")
    row = video_input.mappings[position]
    if video_input.segment_id:
        return {
            "video_id": video_input.video_id,
            "segment_id": video_input.segment_id,
            "frame_idx": int(row["clip_frame_idx"]),
            "frame_timestamp_ms": float(row["clip_timestamp_ms"]),
            "target_timestamp_ms": float(row["target_source_timestamp_ms"]),
            "source_frame_idx": int(row["source_frame_idx"]),
            "source_pts_ms": float(row["source_pts_ms"]),
        }
    return {
        "video_id": video_input.video_id,
        "segment_id": None,
        "frame_idx": int(row["canonical_frame_index"]),
        "frame_timestamp_ms": float(row["timestamp_ms"]),
        "target_timestamp_ms": float(row["timestamp_ms"]),
        "source_frame_idx": int(row["source_frame_idx"]),
        "source_pts_ms": float(row["source_pts_ms"]),
    }
