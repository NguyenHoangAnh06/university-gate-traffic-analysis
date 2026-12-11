#!/usr/bin/env python3
"""Create a deterministic time-sampled frame map without duplicating video frames."""

from __future__ import annotations

import argparse
import bisect
import csv
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fps", type=float, default=10.0, help="Candidate canonical sampling rate")
    parser.add_argument("--label", default="candidate", help="Name for this non-final mapping")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be positive")

    project_dir = Path(__file__).resolve().parents[1]
    data_dir = project_dir / "data"
    manifest = read_csv(data_dir / "manifest.csv")
    output_dir = data_dir / "frame_mapping_sampled" / args.label
    total_frames = 0

    for video in manifest:
        source_rows = read_csv(data_dir / "frame_mapping" / f"{video['video_id']}.csv")
        source_pts = [float(row["source_pts_ms"]) for row in source_rows]
        duration_ms = float(video["duration_sec"]) * 1000
        # The final encoded packet can end after its presentation timestamp.
        # Limit samples to visible source PTS rather than container duration.
        sampled_count = int((source_pts[-1] * args.fps + 1e-7) // 1000) + 1

        sampled_rows: list[dict[str, object]] = []
        for canonical_idx in range(sampled_count):
            target_ms = canonical_idx * 1000 / args.fps
            source_pos = bisect.bisect_left(source_pts, target_ms)
            if source_pos >= len(source_rows):
                raise RuntimeError(f"No source frame at/after {target_ms:.3f}ms in {video['video_id']}")
            selected = source_rows[source_pos]
            pts_ms = float(selected["source_pts_ms"])
            sampled_rows.append(
                {
                    "video_id": video["video_id"],
                    "canonical_frame_index": canonical_idx,
                    "timestamp_ms": round(target_ms, 3),
                    "source_frame_idx": int(selected["canonical_frame_index"]),
                    "source_pts_ms": round(pts_ms, 3),
                    "source_delta_ms": round(pts_ms - target_ms, 3),
                }
            )
        write_csv(output_dir / f"{video['video_id']}.csv", sampled_rows)
        total_frames += len(sampled_rows)
        print(f"{video['video_id']}: {len(sampled_rows)} frames at candidate {args.fps:g} FPS")

    print(f"Wrote {total_frames} sampled mappings under {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
