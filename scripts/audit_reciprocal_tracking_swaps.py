"""Find reciprocal assigned-ID changes between distinct consecutive pseudo tracks."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    groups = defaultdict(dict)
    with args.events.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["event"] != "changed_id" or int(row["gap_frames"]):
                continue
            old, new = int(row["previous_id"]), int(row["current_id"])
            if min(old, new) < 0:
                continue
            key = (row["method"], row["clip"], row["class"], int(row["frame"]))
            groups[key][old, new] = int(row["reference_id"])
    with args.output.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(("method", "clip", "class", "frame", "reference_a", "reference_b", "track_a", "track_b"))
        for key, transitions in sorted(groups.items()):
            for (old, new), reference in sorted(transitions.items()):
                reverse = transitions.get((new, old))
                if old < new and reverse is not None and reverse != reference:
                    writer.writerow((*key, reference, reverse, old, new))


if __name__ == "__main__":
    main()
