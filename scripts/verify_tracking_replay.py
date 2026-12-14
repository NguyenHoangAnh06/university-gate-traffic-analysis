"""Verify that all replay outputs retain each frozen detection and unique frame IDs."""
import argparse
import json
from pathlib import Path

from benchmark_tracking import CLASSES, digest, write


def signature(box):
    return box["class"], tuple(box["xyxy"]), box["conf"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    root = args.root
    baseline = root / "baselines"
    lock = json.loads((baseline / "inputs.lock.json").read_bytes())
    methods = {method: baseline / method for method in lock["methods"]}
    methods["bytetrack_motion"] = root / "offline_motion/bytetrack_motion"
    checked = {}
    for clip, expected in lock["clips"].items():
        source = root / "detect_final" / f"{clip}.jsonl"
        if digest(source) != expected:
            raise ValueError(f"Frozen detector hash mismatch: {clip}")
        with source.open(encoding="utf-8") as stream:
            frames = [sorted(signature(b) for b in json.loads(line)["detections"] if b["class"] in CLASSES)
                      for line in stream]
        checked[clip] = {}
        for method, folder in methods.items():
            if not (folder / f"{clip}.metrics.json").is_file() and args.partial:
                continue
            report = json.loads((folder / f"{clip}.metrics.json").read_bytes())
            with (folder / f"{clip}.jsonl").open(encoding="utf-8") as stream:
                for idx, (line, expected_boxes) in enumerate(zip(stream, frames, strict=True)):
                    row = json.loads(line)
                    boxes = row["detections"]
                    ids = {(box["class"], box["track_id"]) for box in boxes}
                    if row["frame_idx"] != idx or len(ids) != len(boxes) or sorted(map(signature, boxes)) != expected_boxes:
                        raise ValueError(f"Replay mismatch for {method}/{clip}/{idx}")
            if report["frames"] != len(frames):
                raise ValueError(f"Reported frame count mismatch for {method}/{clip}")
            checked[clip][method] = len(frames)
        print(clip, len(checked[clip]), flush=True)
    write(root / ("REPLAY_PARTIAL_AUDIT.json" if args.partial else "REPLAY_AUDIT.json"),
          dict(partial=args.partial, comparisons=sum(map(len, checked.values())), clip_frames=checked))


if __name__ == "__main__":
    main()
