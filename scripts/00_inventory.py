#!/usr/bin/env python3
"""Build a read-only inventory for the 13 self-recorded test videos.

Raw videos stay in ``Video di quay``. This script only writes derived metadata,
frame timestamp maps, contact sheets, and low-resolution preview clips below
``CampusFlow-MOT``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any


VIDEO_ORDER = {
    "hust": ["IMG_8830.MOV", "IMG_8821.MOV", "IMG_8824.MOV"],
    "neu": ["IMG_8831.MOV", "IMG_8828.MOV", "IMG_8827.MOV"],
    "huce": ["IMG_8832.MOV", "IMG_8829.MOV", "IMG_8825.MOV"],
    "vutm": ["IMG_8486.MOV", "IMG_8487.MOV"],
    "ptit": [
        "1794469816924_8152258493545785954_8152258493545785954.mp4",
        "1794469816925_8152258493545785954_8152258493545785954.mp4",
    ],
}

MANIFEST_FIELDS = [
    "video_id",
    "site_id",
    "source_filename",
    "source_path",
    "source_sha256",
    "source_size_bytes",
    "width",
    "height",
    "codec",
    "pixel_format",
    "rotation",
    "fps_nominal",
    "fps_avg",
    "duration_sec",
    "frame_count",
    "vfr_flag",
    "has_audio",
    "camera_motion",
    "lighting",
    "crowd_level",
    "weather",
    "remarks",
    "color_space",
    "color_transfer",
    "color_primaries",
    "hdr_flag",
]


def parse_fraction(value: str | None) -> float | None:
    if not value or value in {"N/A", "0/0"}:
        return None
    try:
        result = float(Fraction(value))
        return result if math.isfinite(result) else None
    except (ValueError, ZeroDivisionError):
        return None


def parse_float(value: Any) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_json(command: list[str]) -> dict[str, Any]:
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    return json.loads(completed.stdout)


def get_packet_pts(ffprobe: str, path: Path) -> list[tuple[float, float | None]]:
    """Return packet PTS in display order; encoded packet order can include B-frames."""
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_packets",
        "-show_entries",
        "packet=pts_time,duration_time",
        "-of",
        "csv=p=0",
        str(path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    packets: list[tuple[float, float | None, int]] = []
    for packet_order, line in enumerate(completed.stdout.splitlines()):
        columns = line.strip().split(",")
        if not columns:
            continue
        pts = parse_float(columns[0])
        if pts is None:
            continue
        duration = parse_float(columns[1]) if len(columns) > 1 else None
        packets.append((pts, duration, packet_order))
    packets.sort(key=lambda packet: (packet[0], packet[2]))
    return [(pts, duration) for pts, duration, _ in packets]


def vfr_from_pts(pts: list[float]) -> str:
    if len(pts) < 3:
        return "unknown"
    deltas = [right - left for left, right in zip(pts, pts[1:])]
    positive = [delta for delta in deltas if delta > 0]
    if len(positive) != len(deltas) or not positive:
        return "unknown"
    median = statistics.median(positive)
    tolerance = max(0.0015, median * 0.05)
    irregular = sum(abs(delta - median) > tolerance for delta in positive)
    return "true" if irregular / len(positive) > 0.01 else "false"


def get_rotation(stream: dict[str, Any]) -> str:
    rotation: float | None = None
    for item in stream.get("side_data_list", []):
        if "rotation" in item:
            rotation = parse_float(item["rotation"])
            break
    if rotation is None:
        rotation = parse_float(stream.get("tags", {}).get("rotate"))
    if rotation is None:
        rotation = 0.0
    return str(round(rotation % 360, 3))


def inspect_video(
    ffprobe: str,
    path: Path,
    video_id: str,
    site_id: str,
    workspace_root: Path,
    mapping_dir: Path,
) -> tuple[dict[str, Any], list[float]]:
    info = run_json(
        [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    )
    streams = info.get("streams", [])
    video_streams = [stream for stream in streams if stream.get("codec_type") == "video"]
    if not video_streams:
        raise RuntimeError(f"No video stream found: {path}")
    video = video_streams[0]
    audio_present = any(stream.get("codec_type") == "audio" for stream in streams)
    format_info = info.get("format", {})
    pts_rows = get_packet_pts(ffprobe, path)
    pts_values = [row[0] for row in pts_rows]

    mapping_dir.mkdir(parents=True, exist_ok=True)
    mapping_path = mapping_dir / f"{video_id}.csv"
    with mapping_path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=["video_id", "raw_frame_index", "source_pts_ms", "canonical_frame_index", "packet_duration_ms"],
        )
        writer.writeheader()
        for index, (pts, duration) in enumerate(pts_rows):
            writer.writerow(
                {
                    "video_id": video_id,
                    "raw_frame_index": index,
                    "source_pts_ms": round(pts * 1000, 3),
                    "canonical_frame_index": index,
                    "packet_duration_ms": "" if duration is None else round(duration * 1000, 3),
                }
            )

    try:
        source_path = path.resolve().relative_to(workspace_root.resolve()).as_posix()
    except ValueError:
        source_path = os.path.relpath(path.resolve(), workspace_root.resolve()).replace("\\", "/")

    side_data_names = [item.get("side_data_type", "") for item in video.get("side_data_list", [])]
    color_transfer = video.get("color_transfer", "")
    hdr = (
        "true"
        if color_transfer in {"smpte2084", "arib-std-b67"}
        or any("Dolby Vision" in name or "DOVI" in name for name in side_data_names)
        else "false"
        if color_transfer in {"bt709", "smpte170m", "bt2020-10"}
        else "unknown"
    )
    duration = parse_float(format_info.get("duration")) or parse_float(video.get("duration"))
    nominal_fps = parse_fraction(video.get("r_frame_rate"))
    average_fps = parse_fraction(video.get("avg_frame_rate"))
    reported_frames = video.get("nb_frames")
    frame_count = int(reported_frames) if str(reported_frames or "").isdigit() else len(pts_rows)
    remarks = []
    if hdr == "true":
        remarks.append("HDR metadata present")
    if frame_count != len(pts_rows):
        remarks.append(f"Packet/nb_frames mismatch: {len(pts_rows)} packets vs {frame_count} reported frames")
    if not audio_present:
        remarks.append("No audio stream")

    row = {
        "video_id": video_id,
        "site_id": site_id,
        "source_filename": path.name,
        "source_path": source_path,
        "source_sha256": sha256_file(path),
        "source_size_bytes": path.stat().st_size,
        "width": video.get("width", ""),
        "height": video.get("height", ""),
        "codec": video.get("codec_name", ""),
        "pixel_format": video.get("pix_fmt", ""),
        "rotation": get_rotation(video),
        "fps_nominal": "" if nominal_fps is None else round(nominal_fps, 6),
        "fps_avg": "" if average_fps is None else round(average_fps, 6),
        "duration_sec": "" if duration is None else round(duration, 6),
        "frame_count": frame_count,
        "vfr_flag": vfr_from_pts(pts_values),
        "has_audio": str(audio_present).lower(),
        "camera_motion": "unknown",
        "lighting": "unknown",
        "crowd_level": "unknown",
        "weather": "unknown",
        "remarks": "; ".join(remarks),
        "color_space": video.get("color_space", ""),
        "color_transfer": color_transfer,
        "color_primaries": video.get("color_primaries", ""),
        "hdr_flag": hdr,
    }
    return row, pts_values


def write_contact_sheet(
    ffmpeg: str,
    path: Path,
    duration: float,
    output_path: Path,
    tone_map_hdr: bool = False,
    columns: int = 4,
    rows: int = 3,
) -> list[float]:
    count = columns * rows
    sample_times = [duration * (index + 0.5) / count for index in range(count)]
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    for sample_time in sample_times:
        command.extend(["-ss", f"{sample_time:.3f}", "-i", str(path)])
    layout: list[str] = []
    filters: list[str] = []
    cell_width, cell_height = 480, 270
    for index in range(count):
        x = (index % columns) * cell_width
        y = (index // columns) * cell_height
        layout.append(f"{x}_{y}")
        tone_map = (
            "zscale=t=linear:npl=100,tonemap=tonemap=hable,"
            "zscale=t=bt709:p=bt709:m=bt709:r=tv,"
            if tone_map_hdr
            else ""
        )
        filters.append(
            f"[{index}:v]trim=end_frame=1,setpts=PTS-STARTPTS,{tone_map}"
            f"scale={cell_width}:{cell_height}:force_original_aspect_ratio=decrease,"
            f"pad={cell_width}:{cell_height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1[v{index}]"
        )
    inputs = "".join(f"[v{index}]" for index in range(count))
    filters.append(f"{inputs}xstack=inputs={count}:layout={'|'.join(layout)}:fill=black[out]")
    command.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-frames:v",
            "1",
            "-c:v",
            "png",
            str(output_path),
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True)
    return sample_times


def write_preview(
    ffmpeg: str, path: Path, duration: float, output_path: Path, tone_map_hdr: bool = False
) -> None:
    clip_duration = min(15.0, duration)
    start = max(0.0, (duration - clip_duration) / 2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    video_filters = "fps=5,"
    if tone_map_hdr:
        video_filters += (
            "zscale=t=linear:npl=100,tonemap=tonemap=hable,"
            "zscale=t=bt709:p=bt709:m=bt709:r=tv,"
        )
    video_filters += "scale=720:-2,format=yuv420p"
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(path),
        "-t",
        f"{clip_duration:.3f}",
        "-vf",
        video_filters,
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "25",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    subprocess.run(command, check=True)


def write_report(rows: list[dict[str, Any]], output_path: Path, total_expected: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = sum(int(row["source_size_bytes"]) for row in rows)
    total_duration = sum(float(row["duration_sec"] or 0) for row in rows)
    lines = [
        "# Dataset audit — 13 video test ngoài miền",
        "",
        "> Metadata do script thu thập. Nhận xét hình ảnh là rà soát ban đầu từ 12 frame lấy đều trên mỗi video; cần xem clip liên tục trước khi khóa Gold segments và FPS benchmark.",
        "",
        "## Tóm tắt inventory",
        "",
        f"- Video tìm thấy: **{len(rows)}/{total_expected}**.",
        f"- Tổng dung lượng: **{total_bytes / 1_000_000_000:.3f} GB** (thập phân).",
        f"- Tổng thời lượng theo metadata: **{total_duration / 60:.2f} phút**.",
        f"- Video có HDR metadata: **{sum(row['hdr_flag'] == 'true' for row in rows)}**.",
        f"- Video có VFR theo kiểm tra PTS packet: **{sum(row['vfr_flag'] == 'true' for row in rows)}**; `unknown`: **{sum(row['vfr_flag'] == 'unknown' for row in rows)}**.",
        "- Frame map được lập từ presentation timestamps của video packets; frame index chuẩn giữ nguyên thứ tự hiển thị sau xử lý rotation.",
        "",
        "## Theo địa điểm",
        "",
        "| Site | Video | Thời lượng (phút) | Codec | Kích thước | FPS avg | HDR | VFR |",
        "|---|---:|---:|---|---|---:|---:|---:|",
    ]
    for site_id in VIDEO_ORDER:
        site_rows = [row for row in rows if row["site_id"] == site_id]
        if not site_rows:
            continue
        site_minutes = sum(float(row["duration_sec"] or 0) for row in site_rows) / 60
        formats = sorted({str(row["codec"]) for row in site_rows})
        dimensions = sorted({f"{row['width']}×{row['height']}" for row in site_rows})
        fps_values = sorted({str(row["fps_avg"]) for row in site_rows})
        hdr_count = sum(row["hdr_flag"] == "true" for row in site_rows)
        vfr_count = sum(row["vfr_flag"] == "true" for row in site_rows)
        lines.append(
            f"| `{site_id}` | {len(site_rows)} | {site_minutes:.2f} | {', '.join(formats)} | {', '.join(dimensions)} | {', '.join(fps_values)} | {hdr_count} | {vfr_count} |"
        )
    lines.extend(
        [
            "",
            "## Quan sát hình ảnh ban đầu",
            "",
            "| Video | Camera | Ánh sáng | Mật độ | Ghi chú |",
            "|---|---|---|---|---|",
        ]
    )
    for row in rows:
        note = str(row.get("remarks", "")).replace("|", "/")
        lines.append(
            f"| `{row['video_id']}` | {row['camera_motion']} | {row['lighting']} | {row['crowd_level']} | {note} |"
        )
    lines.extend(
        [
            "",
            "## Cần kiểm tra tiếp trước khi khóa benchmark",
            "",
            "- Xem các preview liên tục để xác nhận độ ổn định camera, rung, đổi hướng, ánh sáng, thời tiết và motion blur.",
            "- Rà các lớp thực sự có mặt, xe nhỏ/xa, che khuất, đối tượng ngoài taxonomy và các đoạn phù hợp làm Gold.",
            "- 11 file `.MOV` mang metadata HDR HLG/Dolby Vision; kiểm tra pipeline decode/hiển thị CVAT trước khi tạo canonical video.",
            "- Hai file PTIT chỉ 480×854, portrait và có nhiều xe nhỏ ở xa; tính khả năng nhận diện được đối tượng trước khi đưa vào Gold Detection/MOT.",
            "",
            "Contact sheets nằm trong `reports/contact_sheets/`; clip xem nhanh 15 giây nằm trong `reports/previews/`. Visual assets của nguồn HDR được tone-map sang BT.709 để xem, không ghi đè hay chuyển đổi video gốc. Các nhận xét trên là tóm tắt khảo sát ban đầu, không phải GT.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffprobe", required=True, help="Path to ffprobe executable")
    parser.add_argument("--ffmpeg", help="Path to ffmpeg executable; required for visual previews")
    parser.add_argument("--visuals", action="store_true", help="Create 12-frame contact sheets and 15-second previews")
    args = parser.parse_args()

    script_path = Path(__file__).resolve()
    campusflow_dir = script_path.parents[1]
    workspace_root = script_path.parents[2]
    source_root = workspace_root / "Video di quay"
    data_dir = campusflow_dir / "data"
    reports_dir = campusflow_dir / "reports"
    manifest_path = data_dir / "manifest.csv"
    mapping_dir = data_dir / "frame_mapping"
    observations_path = reports_dir / "visual_observations.csv"
    visual_observations: dict[str, dict[str, str]] = {}
    if observations_path.is_file():
        with observations_path.open("r", newline="", encoding="utf-8-sig") as source:
            visual_observations = {
                row["video_id"]: row
                for row in csv.DictReader(source)
                if row.get("video_id")
            }
    rows: list[dict[str, Any]] = []
    contacts_index: list[dict[str, Any]] = []
    errors: list[str] = []

    for site_id, filenames in VIDEO_ORDER.items():
        for ordinal, filename in enumerate(filenames, start=1):
            video_id = f"{site_id}_{ordinal:03d}"
            path = source_root / site_id / filename
            if not path.is_file():
                errors.append(f"Missing expected file: {path}")
                continue
            print(f"[inventory] {video_id} {path.name}", flush=True)
            row, _ = inspect_video(
                args.ffprobe,
                path,
                video_id,
                site_id,
                workspace_root,
                mapping_dir,
            )
            observation = visual_observations.get(video_id, {})
            for field in ("camera_motion", "lighting", "crowd_level", "weather"):
                value = observation.get(field, "").strip()
                if value:
                    row[field] = value
            visual_note = observation.get("notes", "").strip()
            if visual_note:
                row["remarks"] = "; ".join(part for part in (row["remarks"], visual_note) if part)
            rows.append(row)
            if args.visuals:
                if not args.ffmpeg:
                    raise ValueError("--visuals requires --ffmpeg")
                duration = float(row["duration_sec"] or 0)
                if duration <= 0:
                    errors.append(f"Cannot create visual assets; duration is missing for {video_id}")
                    continue
                contact_path = reports_dir / "contact_sheets" / f"{video_id}.png"
                is_hdr = row["hdr_flag"] == "true"
                times = write_contact_sheet(args.ffmpeg, path, duration, contact_path, tone_map_hdr=is_hdr)
                preview_path = reports_dir / "previews" / f"{video_id}.mp4"
                write_preview(args.ffmpeg, path, duration, preview_path, tone_map_hdr=is_hdr)
                contacts_index.extend(
                    {
                        "video_id": video_id,
                        "contact_sheet": contact_path.relative_to(campusflow_dir).as_posix(),
                        "sample_index": index,
                        "sample_timestamp_ms": round(timestamp * 1000, 3),
                    }
                    for index, timestamp in enumerate(times)
                )

    data_dir.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    if contacts_index:
        index_path = reports_dir / "contact_sheets" / "index.csv"
        with index_path.open("w", newline="", encoding="utf-8-sig") as output:
            writer = csv.DictWriter(output, fieldnames=list(contacts_index[0]))
            writer.writeheader()
            writer.writerows(contacts_index)

    write_report(rows, reports_dir / "dataset_audit.md", sum(map(len, VIDEO_ORDER.values())))
    if errors:
        error_path = reports_dir / "inventory_errors.txt"
        error_path.write_text("\n".join(errors) + "\n", encoding="utf-8")
        print("\n".join(errors), file=sys.stderr)
        return 1

    print(f"Wrote {len(rows)} manifest rows to {manifest_path}")
    print(f"Wrote frame maps to {mapping_dir}")
    if args.visuals:
        print(f"Wrote contact sheets and previews under {reports_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
