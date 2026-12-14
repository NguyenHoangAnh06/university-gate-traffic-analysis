"""Summarize the error CSVs by lighting, class and reference box size."""
import csv
from collections import Counter, defaultdict

from analyze_yolo_errors import OUT, write_csv


def read(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    totals = defaultdict(Counter)
    for row in read("reference_errors.csv"):
        key = tuple(row[k] for k in ("model", "lighting", "class", "size"))
        totals[key][row["outcome"]] += int(row["count"])
        if row["video"] == "neu_001":
            totals[key[0], "neu_001", *key[2:]][row["outcome"]] += int(row["count"])
    outcomes = ["matched", "below confidence", "localization", "wrong class", "duplicate competition", "no saved match"]
    write_csv(
        "misses_by_size_and_lighting.csv",
        ["model", "group", "class", "size", "reference_boxes", "missed", "miss_rate", *outcomes],
        [(*key, sum(c.values()), sum(c.values()) - c["matched"], 1 - c["matched"] / sum(c.values()), *(c[k] for k in outcomes))
         for key, c in sorted(totals.items())],
    )
    for key, c in sorted(totals.items()):
        if key[:2] == ("yolov8m", "neu_001") and key[2] in {"person", "motorcycle"}:
            print(key, dict(c))
    runs = read("miss_runs_at_least_1s.csv")
    examples = read("examples.csv")
    print("Long runs:", len(runs), "examples:", len(examples))
    for row in [r for r in runs if r["model"] == "yolov8m" and r["video"] == "neu_001"][:3]:
        print(row)


if __name__ == "__main__":
    main()
