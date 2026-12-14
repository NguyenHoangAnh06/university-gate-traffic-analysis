"""Compare completed CampusFlow 1280 clips against the same locked D1 clips."""
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports" / "finetune_bdd_pilot"
RUN = ROOT / "micro_f1" / "campusflow_1280"


def main():
    with (ROOT / "d1_far_crop_all11" / "metrics.csv").open(encoding="utf-8-sig") as source:
        baseline = {(row["group"], row["detection_class"]): row for row in csv.DictReader(source)
                    if row["method"] == "D1"}
    with (ROOT / "d1_far_crop_all11" / "summary.csv").open(encoding="utf-8-sig") as source:
        baseline.update({(row["group"], "all"): row for row in csv.DictReader(source)
                         if row["method"] == "D1" and row["detection_class"] == "all"})
    if not (RUN / "per_video.json").is_file():
        print("No complete clip yet.")
        return
    clips = json.loads((RUN / "per_video.json").read_text(encoding="utf-8"))
    locked = json.loads((ROOT / "campusflow_test_lock.json").read_text())["videos"]
    if [(r["video"], r["frames"]) for r in clips] != [
        (r["video"], r["frames"]) for r in locked[:len(clips)]
    ]:
        raise ValueError("Completed clips differ from the locked benchmark")
    keys = ("tp", "fp", "fn")
    if len(clips) == len(locked):
        final_path = RUN / "results.json"
        if not final_path.is_file():
            print("Every clip is present. Waiting for aggregate results.")
            return
        final = json.loads(final_path.read_text(encoding="utf-8"))
        for group in ("all", "day", "dark"):
            subset = [clip for clip in clips if group == "all" or clip["lighting"] == group]
            summed = {key: sum(clip["metrics"][key] for clip in subset) for key in keys}
            if any(summed[key] != final[group][key] for key in keys):
                raise ValueError(f"Aggregate counts differ from the per-video counts for {group}")
    report = []
    strata = []
    for clip in clips:
        name = clip["video"]
        old = baseline[name, "all"]
        new = clip["metrics"]
        counts = {key: int(new[key]) - int(old[key]) for key in keys}
        report.append(dict(video=name, frames=clip["frames"], lighting=clip["lighting"],
                           d1_f1=float(old["f1"]), f1_1280=new["f1"],
                           delta_f1_pp=100 * (new["f1"] - float(old["f1"])),
                           delta_tp=counts["tp"], delta_fp=counts["fp"], delta_fn=counts["fn"],
                           fps_1280=clip["frames"] / clip["seconds"]))
        for current in clip["per_class"]:
            label = current["detection_class"]
            prior = baseline[name, label]
            for size in ("small", "medium", "large"):
                gt = int(prior[f"{size}_gt"])
                if gt != current[f"{size}_gt"]:
                    raise ValueError(f"Reference size support differs for {name}/{label}/{size}")
                old_tp = int(prior[f"{size}_tp"])
                new_tp = current[f"{size}_tp"]
                strata.append(dict(video=name, lighting=clip["lighting"], detection_class=label,
                                   size=size, gt=gt, d1_tp=old_tp, candidate_tp=new_tp,
                                   d1_fn=gt-old_tp, candidate_fn=gt-new_tp,
                                   delta_recall_pp=100*(new_tp-old_tp)/gt if gt else None))
    write_csv(RUN / "comparison.csv", report)
    write_csv(RUN / "class_size_comparison.csv", strata)

    class_totals = []
    for label in (row["detection_class"] for row in clips[0]["per_class"]):
        before = micro([baseline[clip["video"], label] for clip in clips])
        after = micro([row for clip in clips for row in clip["per_class"] if row["detection_class"] == label])
        class_totals.append(dict(detection_class=label, **{
            f"{prefix}_{key}": value
            for prefix, metrics in (("d1", before), ("d1_1280", after))
            for key, value in metrics.items()
        }))
    write_csv(RUN / "per_class_comparison.csv", class_totals)
    aggregates = {}
    for group in ("all", "day", "dark"):
        subset = [clip for clip in clips if group == "all" or clip["lighting"] == group]
        if not subset:
            continue
        a = [baseline[clip["video"], "all"] for clip in subset]
        b = [clip["metrics"] for clip in subset]
        aggregates[group] = dict(clips=len(subset), frames=sum(clip["frames"] for clip in subset),
                                 d1=micro(a), d1_1280=micro(b))
    result = dict(complete=len(clips) == len(locked), expected_clips=len(locked), groups=aggregates)
    if len(clips) > 1:
        sensitivity = []
        for omitted in clips:
            subset = [clip for clip in clips if clip["video"] != omitted["video"]]
            before = micro([baseline[clip["video"], "all"] for clip in subset])
            after = micro([clip["metrics"] for clip in subset])
            sensitivity.append(dict(omitted=omitted["video"], clips=len(subset),
                                    delta_f1_pp=100*(after["f1"]-before["f1"])))
        result["leave_one_clip_out"] = sensitivity
    if result["complete"]:
        result["clip_bootstrap"] = bootstrap(clips, baseline)
    (RUN / "paired_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_readable(result, report)


def micro(rows):
    tp, fp, fn = (sum(int(row[key]) for row in rows) for key in ("tp", "fp", "fn"))
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)


def bootstrap(clips, baseline):
    """Paired clip resampling within the lighting groups of the locked benchmark."""
    bins = [[clip for clip in clips if clip["lighting"] == group] for group in ("day", "dark")]
    rng = random.Random(268)
    deltas = []
    for _ in range(10000):
        sample = [clip for group in bins for clip in rng.choices(group, k=len(group))]
        before = micro([baseline[clip["video"], "all"] for clip in sample])
        after = micro([clip["metrics"] for clip in sample])
        deltas.append(100 * (after["f1"] - before["f1"]))
    deltas.sort()
    return dict(resamples=len(deltas), lower_pp=deltas[249], upper_pp=deltas[9749])


def write_readable(result, clips):
    all_clips = result["groups"]["all"]
    status = "Complete" if result["complete"] else "In progress"
    lines = [
        "# CampusFlow D1 960 vs 1280", "",
        f"**{status}** | {all_clips['clips']}/{result['expected_clips']} clips | "
        f"{all_clips['frames']:,} scored frames", "",
        "| Group | Clips | D1 960 micro F1 | D1 1280 micro F1 | Change (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for group, row in result["groups"].items():
        before, after = row["d1"]["f1"], row["d1_1280"]["f1"]
        lines.append(f"| {group} | {row['clips']} | {before:.2%} | {after:.2%} | {100*(after-before):+.2f} |")
    lines += ["", "| Clip | D1 960 | D1 1280 | Change (pp) | Extra TP | Extra FP |",
              "|---|---:|---:|---:|---:|---:|"]
    for clip in clips:
        lines.append(f"| {clip['video']} | {clip['d1_f1']:.2%} | {clip['f1_1280']:.2%} | "
                     f"{clip['delta_f1_pp']:+.2f} | {clip['delta_tp']:+,} | {clip['delta_fp']:+,} |")
    if result.get("leave_one_clip_out"):
        sensitivity = result["leave_one_clip_out"]
        low = min(sensitivity, key=lambda row: row["delta_f1_pp"])
        high = max(sensitivity, key=lambda row: row["delta_f1_pp"])
        lines += ["", f"Leave-one-clip-out change: {low['delta_f1_pp']:+.2f} to "
                  f"{high['delta_f1_pp']:+.2f} pp. Lowest after omitting {low['omitted']}."]
    if "clip_bootstrap" in result:
        ci = result["clip_bootstrap"]
        lines += ["", f"95% paired clip bootstrap interval: {ci['lower_pp']:+.2f} to {ci['upper_pp']:+.2f} pp."]
    lines += ["", "[Live frame counter](D1_PROGRESS.md) | [Counts and per-class results](per_video.json) | "
              "[Class and size comparison](class_size_comparison.csv)", ""]
    (RUN / "COMPARISON.md").write_text("\n".join(lines), encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
