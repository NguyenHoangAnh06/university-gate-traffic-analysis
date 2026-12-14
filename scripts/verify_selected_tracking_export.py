"""Verify a complete batch tracking export against its locked BoT-SORT replay."""
import argparse
import json
from pathlib import Path

from benchmark_tracking import digest, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("export", "baseline", "receipt", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_bytes())
    archived = json.loads((args.baseline / "inputs.lock.json").read_bytes())["clips"]
    if set(receipt) != set(archived) or len(receipt) != 11:
        raise ValueError("Receipt does not cover the 11 locked clips")
    if {p.stem for p in args.export.glob("*.jsonl")} != set(archived):
        raise ValueError("Export does not contain exactly the locked clips")
    checks = {}
    for clip, expected in archived.items():
        row = receipt[clip]
        if row["cache_sha256"] != expected:
            raise ValueError(f"Detector receipt mismatch: {clip}")
        name = f"{clip}.jsonl"
        sha = digest(args.export / name)
        if sha != row["output_sha256"] or sha != digest(args.baseline / "botsort" / name):
            raise ValueError(f"Tracking checksum mismatch: {clip}")
        checks[clip] = {"frames": row["frames"], "sha256": sha}
    frames = sum(row["frames"] for row in checks.values())
    if frames != 21927:
        raise ValueError(f"Expected 21927 frames, got {frames}")
    write(args.output, {"clips": checks, "frames": frames, "exact_archived_match": True})
    print(f"{len(checks)} clips, {frames} frames, exact archived match")


if __name__ == "__main__":
    main()
