"""Assign the selected CampusFlow BoT-SORT IDs to cached detections."""
import argparse
import json
import tempfile
from pathlib import Path

from benchmark_tracking import CLASSES, replay, split


def track_clip(source, size):
    frames = []
    with source.open(encoding="utf-8") as stream:
        for idx, line in enumerate(stream):
            row = json.loads(line)
            if row["frame_idx"] != idx:
                raise ValueError(f"Missing or out-of-order frame at {idx}")
            frames.append(split(row["detections"]))
    if not frames:
        raise ValueError("The detection cache is empty")
    by_class = replay("botsort", frames, size)
    for idx in range(len(frames)):
        yield dict(frame_idx=idx, detections=[box for cls in CLASSES for box in by_class[cls][idx]])


def write_clip(source, output, size, expected_frames=None):
    if output.exists():
        raise FileExistsError(output)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".", suffix=".partial",
                                     mode="w", encoding="utf-8", delete=False) as stream:
        temp = Path(stream.name)
        try:
            count = 0
            for row in track_clip(source, size):
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                count += 1
            if expected_frames is not None and count != expected_frames:
                raise ValueError(f"{source}: expected {expected_frames} frames, got {count}")
            stream.close()
            if output.exists():
                raise FileExistsError(output)
            temp.rename(output)
        finally:
            stream.close()
            temp.unlink(missing_ok=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    args = parser.parse_args()
    if min(args.width, args.height) <= 0:
        parser.error("Width and height must be positive")
    write_clip(args.input, args.output, (args.height, args.width))


if __name__ == "__main__":
    main()
