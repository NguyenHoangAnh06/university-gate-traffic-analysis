#!/usr/bin/env python3
"""Convert blind CVAT video exports into canonical frame and annotation JSONL."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any
import xml.etree.ElementTree as ET


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def load_class_ids(path: Path) -> dict[str, int]:
    class_ids: dict[str, int] = {}
    current_id: int | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        id_match = re.match(r"\s*-\s+id:\s*(\d+)\s*$", line)
        name_match = re.match(r"\s+name:\s*([A-Za-z0-9_]+)\s*$", line)
        if id_match:
            current_id = int(id_match.group(1))
        elif name_match and current_id is not None:
            class_ids[name_match.group(1)] = current_id
            current_id = None
    if not class_ids:
        raise RuntimeError(f"Could not read class IDs from {path}")
    return class_ids


def archive_members(zf: zipfile.ZipFile) -> tuple[str, list[str]]:
    xml_members = [name for name in zf.namelist() if PurePosixPath(name).name == "annotations.xml"]
    if len(xml_members) != 1:
        raise RuntimeError(f"Expected one annotations.xml in {zf.filename}, found {len(xml_members)}")
    image_members = [
        name for name in zf.namelist()
        if PurePosixPath(name).suffix.lower() in {".png", ".jpg", ".jpeg"}
        and "images" in PurePosixPath(name).parts
    ]
    for name in [xml_members[0], *image_members]:
        p = PurePosixPath(name)
        if p.is_absolute() or ".." in p.parts:
            raise RuntimeError(f"Unsafe path in CVAT archive: {name}")
    return xml_members[0], image_members


def image_index(name: str) -> int:
    stem = PurePosixPath(name).stem
    match = re.search(r"(\d+)$", stem)
    if not match:
        raise RuntimeError(f"Cannot recover frame number from CVAT image name: {name}")
    return int(match.group(1))


def shape_attributes(shape: ET.Element, track_attributes: dict[str, str]) -> dict[str, str]:
    values = dict(track_attributes)
    for item in shape.findall("attribute"):
        if item.get("name"):
            values[item.get("name", "")] = item.text or ""
    return values


def as_bool(value: str | None, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes"}


def load_track_boxes(track: ET.Element, frame_count: int) -> list[dict[str, Any]]:
    track_attrs = {
        item.get("name", ""): item.text or ""
        for item in track.findall("attribute")
        if item.get("name")
    }
    states: list[dict[str, Any]] = []
    for shape in track.findall("box"):
        frame = int(shape.get("frame", "-1"))
        if frame < 0 or frame >= frame_count:
            raise RuntimeError(f"CVAT frame {frame} is outside task range 0..{frame_count - 1}")
        bbox = tuple(float(shape.get(key, "nan")) for key in ("xtl", "ytl", "xbr", "ybr"))
        if not all(math.isfinite(value) for value in bbox):
            raise RuntimeError(f"Non-finite box in track {track.get('id')} frame {frame}")
        states.append(
            {
                "frame": frame,
                "bbox": bbox,
                "outside": as_bool(shape.get("outside")),
                "occluded": as_bool(shape.get("occluded")),
                "attributes": shape_attributes(shape, track_attrs),
            }
        )
    states.sort(key=lambda item: item["frame"])
    if len({item["frame"] for item in states}) != len(states):
        raise RuntimeError(f"Duplicate box frame in CVAT track {track.get('id')}")
    return states


def interpolate_track(
    states: list[dict[str, Any]], frame_count: int
) -> list[tuple[int, tuple[float, float, float, float], bool, dict[str, str]]]:
    """Expand CVAT box keyframes using linear interpolation between visible states."""
    result: list[tuple[int, tuple[float, float, float, float], bool, dict[str, str]]] = []
    if not states:
        return result
    for state_index, current in enumerate(states):
        current_frame = current["frame"]
        if current["outside"]:
            continue
        following = states[state_index + 1] if state_index + 1 < len(states) else None
        stop = following["frame"] if following is not None else frame_count
        stop = min(stop, frame_count)
        for frame in range(current_frame, stop):
            ratio = 0.0
            if following is not None and following["frame"] > current_frame:
                ratio = (frame - current_frame) / (following["frame"] - current_frame)
            bbox = current["bbox"]
            if following is not None:
                bbox = tuple(
                    start + ratio * (end - start)
                    for start, end in zip(current["bbox"], following["bbox"])
                )
            result.append((frame, bbox, current["occluded"], current["attributes"]))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", type=Path, default=Path("review/cvat_exports/gold_pilot_raw"))
    parser.add_argument("--annotations-out", type=Path, default=Path("gt/canonical_annotations.jsonl"))
    parser.add_argument("--frames-out", type=Path, default=Path("gt/frames.jsonl"))
    parser.add_argument("--images-out", type=Path, default=Path("gt/images"))
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parents[1]
    export_dir = (project_dir / args.export_dir).resolve()
    annotations_out = (project_dir / args.annotations_out).resolve()
    frames_out = (project_dir / args.frames_out).resolve()
    images_out = (project_dir / args.images_out).resolve()

    segments = read_csv(project_dir / "data/gold_segments.csv")
    mappings = read_csv(project_dir / "data/gold_frame_mapping.csv")
    manifest = {row["video_id"]: row for row in read_csv(project_dir / "data/manifest.csv")}
    import_index = {row["segment_id"]: row for row in read_csv(project_dir / "review/cvat_import/index.csv")}
    class_ids = load_class_ids(project_dir / "configs/classes.yaml")
    expected_segments = {row["segment_id"] for row in segments}
    frame_maps: dict[str, dict[int, dict[str, str]]] = {segment_id: {} for segment_id in expected_segments}
    for row in mappings:
        segment_id = row["segment_id"]
        frame_idx = int(row["clip_frame_idx"])
        if segment_id not in frame_maps or frame_idx in frame_maps[segment_id]:
            raise RuntimeError(f"Unexpected or duplicate frame mapping: {segment_id} frame {frame_idx}")
        frame_maps[segment_id][frame_idx] = row

    exports = {path.stem: path for path in export_dir.glob("*.zip") if zipfile.is_zipfile(path)}
    if set(exports) != expected_segments:
        raise RuntimeError(
            f"Expected one CVAT ZIP per segment. Missing={sorted(expected_segments - set(exports))}; "
            f"unexpected={sorted(set(exports) - expected_segments)}"
        )

    annotations: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    global_image_id = 1
    for segment in segments:
        segment_id = segment["segment_id"]
        video_id = segment["video_id"]
        clip_frames = frame_maps[segment_id]
        expected_count = len(clip_frames)
        if set(clip_frames) != set(range(expected_count)):
            raise RuntimeError(f"Non-contiguous CVAT frame map for {segment_id}")
        if video_id not in manifest or segment_id not in import_index:
            raise RuntimeError(f"Missing source metadata for {segment_id}")

        archive_path = exports[segment_id]
        with zipfile.ZipFile(archive_path) as zf:
            xml_member, image_members = archive_members(zf)
            root = ET.fromstring(zf.read(xml_member))
            version = root.findtext("version", default="")
            if version != "1.1":
                raise RuntimeError(f"Unsupported CVAT XML version {version!r} in {archive_path.name}")
            task = root.find("meta/task")
            if task is None:
                raise RuntimeError(f"Missing task metadata in {archive_path.name}")
            task_name = task.findtext("name", default="")
            if task_name and task_name != segment_id:
                raise RuntimeError(f"Task name {task_name!r} does not match {segment_id!r}")
            task_size = int(task.findtext("size", default="-1"))
            if task_size != expected_count:
                raise RuntimeError(f"CVAT frame count {task_size} != map count {expected_count} for {segment_id}")

            numbered_images: dict[int, str] = {}
            for member in image_members:
                idx = image_index(member)
                if idx in numbered_images:
                    raise RuntimeError(f"Duplicate image index {idx} in {archive_path.name}")
                numbered_images[idx] = member
            if set(numbered_images) != set(range(expected_count)):
                raise RuntimeError(f"CVAT images do not cover every frame for {segment_id}")

            frame_file_names: dict[int, str] = {}
            for frame_idx, member in sorted(numbered_images.items()):
                suffix = PurePosixPath(member).suffix.lower()
                relative_image = PurePosixPath(segment_id, f"frame_{frame_idx:06d}{suffix}")
                destination = images_out.joinpath(*relative_image.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output)
                frame_file_names[frame_idx] = relative_image.as_posix()

            width = int(import_index[segment_id]["width"])
            height = int(import_index[segment_id]["height"])
            for frame_idx in range(expected_count):
                mapping = clip_frames[frame_idx]
                frames.append(
                    {
                        "image_id": global_image_id,
                        "video_id": video_id,
                        "segment_id": segment_id,
                        "frame_idx": frame_idx,
                        "timestamp_ms": float(mapping["source_pts_ms"]),
                        "target_timestamp_ms": float(mapping["target_source_timestamp_ms"]),
                        "source_frame_idx": int(mapping["source_frame_idx"]),
                        "source_pts_ms": float(mapping["source_pts_ms"]),
                        "file_name": PurePosixPath("images", frame_file_names[frame_idx]).as_posix(),
                        "width": width,
                        "height": height,
                        "is_empty": False,
                    }
                )
                global_image_id += 1

            track_rows: list[tuple[int, str, int, list[tuple[int, tuple[float, float, float, float], bool, dict[str, str]]]]] = []
            for track in root.findall("track"):
                label = track.get("label", "")
                if label not in class_ids:
                    raise RuntimeError(f"Unknown CVAT label {label!r} in {segment_id}")
                states = load_track_boxes(track, expected_count)
                if states:
                    first_visible = min((state["frame"] for state in states if not state["outside"]), default=expected_count)
                    expanded = interpolate_track(states, expected_count)
                    track_rows.append((first_visible, track.get("id", ""), class_ids[label], expanded))

            track_rows.sort(key=lambda row: (row[0], row[1]))
            track_ids = {raw_id: mapped_id for mapped_id, (_, raw_id, _, _) in enumerate(track_rows, start=1)}
            for _, raw_track_id, class_id, expanded in track_rows:
                for frame_idx, bbox, occluded, attributes in expanded:
                    mapping = clip_frames[frame_idx]
                    annotations.append(
                        {
                            "video_id": video_id,
                            "segment_id": segment_id,
                            "frame_idx": frame_idx,
                            "timestamp_ms": float(mapping["source_pts_ms"]),
                            "target_timestamp_ms": float(mapping["target_source_timestamp_ms"]),
                            "source_frame_idx": int(mapping["source_frame_idx"]),
                            "track_id": track_ids[raw_track_id],
                            "class_id": class_id,
                            "bbox_xyxy": [round(value, 3) for value in bbox],
                            "occluded": occluded,
                            "truncated": as_bool(attributes.get("truncated")),
                            "ignore": as_bool(attributes.get("ignore")),
                            "annotation_status": attributes.get("review_status", "needs_review"),
                            "uncertainty_reason": attributes.get("uncertainty_reason", "none"),
                            "source": ["cvat_manual"],
                        }
                    )

    counts: dict[tuple[str, int], int] = {}
    for row in annotations:
        key = (row["segment_id"], row["frame_idx"])
        counts[key] = counts.get(key, 0) + 1
    for frame in frames:
        frame["is_empty"] = counts.get((frame["segment_id"], frame["frame_idx"]), 0) == 0

    annotations.sort(key=lambda row: (row["segment_id"], row["frame_idx"], row["track_id"]))
    frames.sort(key=lambda row: (row["segment_id"], row["frame_idx"]))
    write_jsonl(annotations_out, annotations)
    write_jsonl(frames_out, frames)
    print(f"Imported {len(annotations)} frame-level boxes across {len(frames)} frames")
    print(f"Canonical annotations: {annotations_out}")
    print(f"Frame ledger: {frames_out}")
    print(f"CVAT frame images: {images_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
