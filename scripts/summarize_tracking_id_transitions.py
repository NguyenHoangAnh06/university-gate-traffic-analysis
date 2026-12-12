"""Split observed ID changes by whether each endpoint has an assigned track."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    groups = defaultdict(Counter)
    labels = {
        (True, True): "changed_assigned_id",
        (True, False): "lost_assignment",
        (False, True): "gained_assignment",
        (False, False): "both_unassigned",
    }
    with args.events.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["event"] != "changed_id":
                continue
            prior, current = int(row["previous_id"]), int(row["current_id"])
            transition = labels[prior >= 0, current >= 0]
            gap = "with_gap" if int(row["gap_frames"]) else "consecutive"
            groups[row["method"], row["clip"], row["class"], gap][transition] += 1
            groups[row["method"], "all", "all", gap][transition] += 1
    if not groups:
        raise ValueError("No changed-ID observations found")
    with args.output.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(("method", "clip", "class", "gap", *labels.values(), "total"))
        for key, counts in sorted(groups.items()):
            writer.writerow((*key, *(counts[label] for label in labels.values()), sum(counts.values())))


if __name__ == "__main__":
    main()
