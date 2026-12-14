"""Align independently reviewed CVAT for video XML to CampusFlow benchmark frames."""
import argparse
import csv
import importlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

parser_helpers = importlib.import_module("07_import_cvat_review")
CLASSES = {"pedestrian": "person", "motorcycle": "motorcycle", "car": "car", "bus": "bus", "truck": "truck"}


def align(xml, segment, mapping):
    root = ET.parse(xml).getroot()
    task = root.find("meta/task")
    frames = [row for row in mapping if row["segment"] == segment]
    if not frames or [int(row["review_index"]) for row in frames] != list(range(len(frames))):
        raise ValueError("Missing or non-contiguous frame mapping")
    if (task is None or task.findtext("name") != f"{segment}_benchmark_frames_gold"
            or int(task.findtext("size", "0")) != len(frames)):
        raise ValueError("CVAT export does not match segment and frame count")
    if not root.findall("track") or root.findall("image"):
        raise ValueError("Expected a nonempty CVAT for video track export")
    result = [dict(video=row["video"], frame_idx=int(row["frame"]), detections=[]) for row in frames]
    seen = set()
    for track in root.findall("track"):
        track_id = int(track.attrib["id"])
        if track_id in seen:
            raise ValueError(f"Duplicate track {track_id}")
        seen.add(track_id)
        category = CLASSES[track.attrib["label"]]
        states = parser_helpers.load_track_boxes(track, len(frames))
        for index, box, occluded, attrs in parser_helpers.interpolate_track(states, len(frames)):
            result[index]["detections"].append(dict(
                track_id=track_id, xyxy=box, occluded=occluded,
                ignore=parser_helpers.as_bool(attrs.get("ignore")),
                review_status=attrs.get("review_status", "needs_review"),
                uncertainty_reason=attrs.get("uncertainty_reason", "none"),
                **{"class": category}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("segment")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = Path(__file__).resolve().parents[1] / "reports/tracking/GOLD_REVIEW_FRAMES.csv"
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        result = align(args.xml, args.segment, list(csv.DictReader(stream)))
    with args.output.open("x", encoding="utf-8") as stream:
        for row in result:
            stream.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
