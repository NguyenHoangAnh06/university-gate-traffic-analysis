"""Export BoT-SORT JSONL for the locked CampusFlow clips, without annotations."""
import argparse
import json
from pathlib import Path

from PIL import Image

from benchmark_tracking import digest, write
from track_campusflow_boxes import write_clip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "frames", "benchmark_lock", "cache_lock", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    lock = json.loads(args.cache_lock.read_bytes())
    if digest(args.benchmark_lock) != lock["benchmark"]:
        raise ValueError("Benchmark lock checksum mismatch")
    clips = json.loads(args.benchmark_lock.read_bytes())["videos"]
    if len(clips) != 11 or {row["video"] for row in clips} != set(lock["clips"]):
        raise ValueError("Expected matching locks for the 11 benchmark clips")
    if digest(args.cache / "frozen_config.json") != lock["detector_config"]:
        raise ValueError("Detector configuration checksum mismatch")
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = args.output / "EXPORT.json"
    completed = json.loads(receipt.read_bytes()) if receipt.exists() else {}
    for clip in clips:
        name = clip["video"]
        source, target = args.cache / f"{name}.jsonl", args.output / f"{name}.jsonl"
        cache_sha = digest(source)
        if cache_sha != lock["clips"][name]:
            raise ValueError(f"Detector checksum mismatch: {name}")
        with Image.open(args.frames / name / "000000.jpg") as image:
            size = (image.height, image.width)
        expected = {"frames": clip["frames"], "size_hw": list(size), "cache_sha256": cache_sha}
        if target.exists():
            if completed.get(name) != dict(expected, output_sha256=digest(target)):
                raise ValueError(f"Existing output does not match its receipt: {target}")
        else:
            write_clip(source, target, size, clip["frames"])
            completed[name] = dict(expected, output_sha256=digest(target))
            write(receipt, completed)
        print(f"{name}: {clip['frames']} frames", flush=True)


if __name__ == "__main__":
    main()
