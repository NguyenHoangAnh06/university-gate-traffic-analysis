"""Compare a locked candidate against the YOLO26x shared-confidence NMS replay."""
import argparse
import csv
import json
from pathlib import Path

from compare_d1_micro_f1_campusflow import bootstrap, micro


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline-classes", type=Path)
    args = parser.parse_args()
    locked = json.loads(args.benchmark.read_text(encoding="utf-8"))["videos"]
    with args.baseline.open(encoding="utf-8-sig", newline="") as source:
        baseline = {(row["video"], "all"): row for row in csv.DictReader(source)}
    clips = json.loads((args.run / "per_video.json").read_text(encoding="utf-8"))
    keys = ("video", "lighting", "frames")
    if not clips or [tuple(row[key] for key in keys) for row in clips] != [
        tuple(row[key] for key in keys) for row in locked[:len(clips)]
    ]:
        raise ValueError("Candidate clips differ from ordered benchmark manifest")
    if set(baseline) != {(row["video"], "all") for row in locked}:
        raise ValueError("Baseline does not cover the locked benchmark")
    for row in clips:
        old = baseline[row["video"], "all"]
        new = row["metrics"]
        if int(old["tp"]) + int(old["fn"]) != new["tp"] + new["fn"]:
            raise ValueError(f"Candidate reference support differs for {row['video']}")

    def compare(subset):
        old = micro([baseline[row["video"], "all"] for row in subset])
        new = micro([row["metrics"] for row in subset])
        return dict(baseline=old, candidate=new, delta_pp=100 * (new["f1"] - old["f1"]),
                    videos=len(subset), frames=sum(row["frames"] for row in subset))

    groups = {"all": compare(clips)}
    for lighting in ("day", "dark"):
        subset = [row for row in clips if row["lighting"] == lighting]
        if subset:
            groups[lighting] = compare(subset)
    final_path = args.run / "results.json"
    complete = len(clips) == len(locked) and final_path.is_file()
    report = dict(complete=complete, expected_clips=len(locked), groups=groups,
                  clips=[dict(video=row["video"], **compare([row])) for row in clips])
    if complete:
        final = json.loads(final_path.read_text(encoding="utf-8"))
        for group, row in groups.items():
            if any(row["candidate"][key] != final[group][key] for key in ("tp", "fp", "fn")):
                raise ValueError(f"Candidate aggregate mismatch for {group}")
        report["bootstrap"] = bootstrap(clips, baseline)
        classes_path = args.baseline_classes
        if classes_path is None and args.baseline.name == "nms_055_clips.csv":
            classes_path = args.baseline.with_name("nms_055_classes.json")
        if classes_path:
            classes = json.loads(classes_path.read_text(encoding="utf-8"))
            comparison = {}
            for label, baseline_row in classes.items():
                matched = [[row for row in clip["per_class"] if row["detection_class"] == label]
                           for clip in clips]
                if any(len(rows) != 1 for rows in matched):
                    raise ValueError(f"Candidate class coverage mismatch for {label}")
                old = micro([baseline_row])
                new = micro([rows[0] for rows in matched])
                if old["tp"] + old["fn"] != new["tp"] + new["fn"]:
                    raise ValueError(f"Candidate class support differs for {label}")
                comparison[label] = dict(baseline=old, candidate=new,
                                         delta_pp=100 * (new["f1"] - old["f1"]) if
                                         new["f1"] is not None and old["f1"] is not None else None)
            for policy in ("baseline", "candidate"):
                if micro([row[policy] for row in comparison.values()]) != groups["all"][policy]:
                    raise ValueError(f"Class totals do not match pooled {policy} counts")
            report["classes"] = comparison
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
