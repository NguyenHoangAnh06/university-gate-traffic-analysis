"""Check external video splits before selecting training frames."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from inventory_campusflow_test import DATA, PROJECT

SPLITS = {"train", "dev", "holdout"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify(path, protected_hashes):
    by_camera, by_session, by_hash = {}, {}, {}
    entries = []
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        required = {"video_path", "camera_id", "recording_session", "split"}
        if not required <= set(rows.fieldnames or []):
            raise ValueError(f"Required CSV columns: {', '.join(sorted(required))}")
        for line, row in enumerate(rows, start=2):
            values = {key: (row[key] or "").strip() for key in required}
            if not all(values.values()) or values["split"] not in SPLITS:
                raise ValueError(f"Missing source metadata or invalid split on CSV row {line}")
            video = (path.parent / values["video_path"]).resolve(strict=True)
            split = values["split"]
            if not video.is_file() or video.suffix.lower() not in VIDEO_EXTENSIONS:
                raise ValueError(f"Expected a video file: {video}")
            for mapping, name in ((by_camera, "camera_id"), (by_session, "recording_session")):
                key = values[name].casefold()
                if mapping.setdefault(key, split) != split:
                    raise ValueError(f"{name} {values[name]!r} occurs in multiple splits")
            digest = file_hash(video)
            if digest in protected_hashes:
                raise ValueError(f"Reserved CampusFlow source duplicated on row {line}: {video}")
            if digest in by_hash:
                raise ValueError(f"Duplicate source video on rows {by_hash[digest]} and {line}")
            by_hash[digest] = line
            entries.append(dict(values, video_path=str(video), sha256=digest))
    counts = Counter(row["split"] for row in entries)
    if set(counts) != SPLITS:
        raise ValueError("Train, dev and holdout must each contain an external recording")
    return dict(split_counts=dict(counts), sources=entries,
                scope="Exact-file duplicate checks and declared camera/session split checks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    protected = set(json.loads((DATA / "dataset_manifest.json").read_text(
        encoding="utf-8"))["source_video_hashes"].values())
    sources = PROJECT.parent / "Video di quay"
    videos = [path for path in sources.rglob("*") if path.is_file()
              and path.suffix.lower() in VIDEO_EXTENSIONS]
    if len(videos) != 13:
        raise ValueError(f"Expected the 13 reserved source videos, found {len(videos)}")
    protected.update(file_hash(path) for path in videos)
    report = verify(args.manifest, protected)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
