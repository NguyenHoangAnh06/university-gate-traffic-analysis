#!/usr/bin/env python3
"""Prepare deterministic 10-FPS pilot clips and source-frame mappings for CVAT."""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import subprocess
from pathlib import Path
from typing import Any


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def save_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def probe_video(ffprobe: str, path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", required=True, help="Path to ffmpeg executable")
    parser.add_argument("--ffprobe", required=True, help="Path to ffprobe executable")
    args = parser.parse_args()

    script_path = Path(__file__).resolve()
    project_dir = script_path.parents[1]
    workspace_root = script_path.parents[2]
    manifest = {row["video_id"]: row for row in load_csv(project_dir / "data" / "manifest.csv")}
    segments = load_csv(project_dir / "data" / "gold_segments.csv")
    mapping_root = project_dir / "data" / "frame_mapping"
    output_root = project_dir / "review" / "cvat_import"
    map_rows: list[dict[str, Any]] = []
    clip_index: list[dict[str, Any]] = []

    for segment in segments:
        video_id = segment["video_id"]
        source_row = manifest[video_id]
        source_path = workspace_root / Path(source_row["source_path"])
        mapping_rows = load_csv(mapping_root / f"{video_id}.csv")
        pts_ms = [float(row["source_pts_ms"]) for row in mapping_rows]
        source_indices = [int(row["canonical_frame_index"]) for row in mapping_rows]
        source_frame_count = len(mapping_rows)

        start_ms = float(segment["start_ms"])
        end_ms = float(segment["end_ms"])
        fps = int(segment["benchmark_fps"])
        duration_ms = end_ms - start_ms
        expected_frames = round(duration_ms * fps / 1000)
        selected: list[tuple[int, float, float]] = []
        for clip_frame_idx in range(expected_frames):
            target_ms = start_ms + clip_frame_idx * 1000 / fps
            source_pos = bisect.bisect_left(pts_ms, target_ms)
            if source_pos >= source_frame_count:
                raise RuntimeError(f"No source frame at/after target {target_ms}ms for {video_id}")
            source_pts = pts_ms[source_pos]
            selected.append((source_indices[source_pos], source_pts, target_ms))

        # The fps filter's round=up mode selects the first decoded frame at or
        # after each target sample timestamp; keep the mapping rule explicit.
        if any(source_index >= source_frame_count for source_index, _, _ in selected):
            raise RuntimeError(f"Invalid source frame index in {segment['segment_id']}")
        if any(right[0] <= left[0] for left, right in zip(selected, selected[1:])):
            raise RuntimeError(f"Repeated or non-monotonic source frame in {segment['segment_id']}")

        output_path = output_root / f"{segment['segment_id']}.mp4"
        hdr = source_row.get("hdr_flag") == "true"
        filters = [f"fps={fps}:round=up:start_time=0"]
        if hdr:
            filters.extend(
                [
                    "zscale=t=linear:npl=100",
                    "tonemap=tonemap=hable",
                    "zscale=t=bt709:p=bt709:m=bt709:r=tv",
                ]
            )
        filters.extend([f"setpts=N/({fps}*TB)", "format=yuv420p"])
        command = [
            args.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start_ms / 1000:.3f}",
            "-i",
            str(source_path),
            "-t",
            f"{duration_ms / 1000:.3f}",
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
            "-r",
            str(fps),
        ]
        if hdr:
            command.extend(["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"])
        command.extend(["-movflags", "+faststart", str(output_path)])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[pilot] {segment['segment_id']} ({expected_frames} frames)", flush=True)
        subprocess.run(command, check=True)

        output_info = probe_video(args.ffprobe, output_path)
        output_streams = [s for s in output_info.get("streams", []) if s.get("codec_type") == "video"]
        if not output_streams:
            raise RuntimeError(f"No video stream in generated pilot clip: {output_path}")
        output_stream = output_streams[0]
        reported_frames = output_stream.get("nb_frames")
        if reported_frames and int(reported_frames) != expected_frames:
            raise RuntimeError(
                f"Frame-count mismatch for {segment['segment_id']}: expected {expected_frames}, got {reported_frames}"
            )

        for clip_frame_idx, (source_frame_idx, source_pts, target_ms) in enumerate(selected):
            map_rows.append(
                {
                    "video_id": video_id,
                    "segment_id": segment["segment_id"],
                    "clip_frame_idx": clip_frame_idx,
                    "clip_timestamp_ms": round(clip_frame_idx * 1000 / fps, 3),
                    "target_source_timestamp_ms": round(target_ms, 3),
                    "source_frame_idx": source_frame_idx,
                    "source_pts_ms": round(source_pts, 3),
                    "source_delta_ms": round(source_pts - target_ms, 3),
                }
            )
        clip_index.append(
            {
                "video_id": video_id,
                "segment_id": segment["segment_id"],
                "clip_path": output_path.relative_to(project_dir).as_posix(),
                "start_ms": segment["start_ms"],
                "end_ms": segment["end_ms"],
                "fps": fps,
                "frame_count": expected_frames,
                "width": output_stream.get("width", ""),
                "height": output_stream.get("height", ""),
                "codec": output_stream.get("codec_name", ""),
                "color_transfer": output_stream.get("color_transfer", ""),
            }
        )

    save_csv(
        project_dir / "data" / "gold_frame_mapping.csv",
        map_rows,
        [
            "video_id",
            "segment_id",
            "clip_frame_idx",
            "clip_timestamp_ms",
            "target_source_timestamp_ms",
            "source_frame_idx",
            "source_pts_ms",
            "source_delta_ms",
        ],
    )
    save_csv(output_root / "index.csv", clip_index, list(clip_index[0]))
    print(f"Wrote {len(clip_index)} CVAT import clips and {len(map_rows)} frame mappings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
