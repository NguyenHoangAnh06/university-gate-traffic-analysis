"""Verify the V2 transfer only removes frozen predictions and compare paired metrics."""
import csv
import json
from collections import Counter

from audit_campusflow_v2_baseline import OUTPUT, RUN
from compare_d1_source_transfer import main as compare
from inventory_campusflow_test import OUT


def write_summary(report, clip_stats):
    pooled = report["groups"]["all"]
    interval = report["bootstrap"]
    elapsed = sum(c["seconds"] for c in clip_stats)
    fps = pooled["frames"] / elapsed
    promotes = pooled["delta_pp"] >= .30 and interval["lower_pp"] > 0
    decision = ("Đạt ngưỡng F1 và khoảng tin cậy. Cần xem ảnh và kết quả theo khu vực trước khi chốt."
                if promotes else "Giữ cấu hình baseline 84,84% micro-F1.")
    lines = [
        "# Kết quả kiểm chứng CampusFlow V2", "", decision, "",
        f"Đã đối chiếu {pooled['frames']:,} frame của {pooled['videos']} clip.",
        f"Precision {100*pooled['candidate']['precision']:.3f}% và "
        f"Recall {100*pooled['candidate']['recall']:.3f}%.",
        f"Tốc độ gồm suy luận, chấm và ghi kết quả đạt {fps:.2f} frame/giây.",
        f"Khoảng bootstrap ghép cặp 95% theo clip là {interval['lower_pp']:+.3f} đến "
        f"{interval['upper_pp']:+.3f} điểm phần trăm.",
        "",
        "| Nhóm | F1 baseline | F1 V2 | Thay đổi (điểm %) | TP V2 | FP V2 | FN V2 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    items = (list(report["groups"].items()) + list(report["classes"].items())
             + [(row["video"], row) for row in report["clips"]])
    for label, row in items:
        baseline, candidate = row["baseline"], row["candidate"]
        lines.append(
            f"| {label} | {100*baseline['f1']:.3f}% | {100*candidate['f1']:.3f}% | "
            f"{row['delta_pp']:+.3f} | {candidate['tp']:,} | {candidate['fp']:,} | {candidate['fn']:,} |"
        )
    lines.extend(["", "[Số liệu và khoảng tin cậy](campusflow_context_comparison.json) · "
                  "[Cấu hình đã khóa](campusflow_context_run/frozen_config.json)"])
    (OUTPUT/"CAMPUSFLOW_RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    import sys

    trial = OUTPUT / "campusflow_context_run"
    lock = OUT / "campusflow_test_lock.json"
    videos = json.loads(lock.read_text(encoding="utf8"))["videos"]
    baseline = {x["video"]:x for x in json.loads((RUN/"per_video.json").read_text())}
    removed = Counter()
    for video in videos:
        name = video["video"]
        with (RUN/f"{name}.jsonl").open(encoding="utf8") as a, (trial/f"{name}.jsonl").open(encoding="utf8") as b:
            count = 0
            for old, new in zip(a,b,strict=True):
                before, after = json.loads(old), json.loads(new)
                if before["frame_idx"] != count or after["frame_idx"] != count:
                    raise ValueError(f"Frame order mismatch {name}/{count}")
                old_boxes = Counter(json.dumps(d,sort_keys=True) for d in before["detections"])
                new_boxes = Counter(json.dumps(d,sort_keys=True) for d in after["detections"])
                if new_boxes - old_boxes:
                    raise ValueError(f"Unexpected new/changed detections {name}/{count}")
                for box,n in (old_boxes-new_boxes).items():
                    label = json.loads(box)["class"]
                    if label == "car":
                        raise ValueError(f"Unexpected car suppression {name}/{count}")
                    removed[label] += n
                count += 1
            if count != video["frames"]:
                raise ValueError(f"Incomplete clip {name}")
        print(f"Verified {name}: {count} frames", flush=True)
    (OUTPUT/"campusflow_context_removed.json").write_text(json.dumps(removed,indent=2),encoding="utf8")
    baseline_csv = OUTPUT/"campusflow_baseline_clips.csv"
    classes = {}
    with baseline_csv.open("w",encoding="utf8",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=("video","tp","fp","fn"))
        writer.writeheader()
        for name,row in baseline.items():
            writer.writerow(dict(video=name,**{k:row["metrics"][k] for k in ("tp","fp","fn")}))
            for label in row["per_class"]:
                classes.setdefault(label["detection_class"],Counter()).update({k:label[k] for k in ("tp","fp","fn")})
    class_file = OUTPUT/"campusflow_baseline_classes.json"
    class_file.write_text(json.dumps(classes,indent=2),encoding="utf8")
    comparison = OUTPUT/"campusflow_context_comparison.json"
    sys.argv = [sys.argv[0],str(lock),str(baseline_csv),str(trial),
                str(comparison),"--baseline-classes",str(class_file)]
    compare()
    report = json.loads(comparison.read_text(encoding="utf8"))
    clip_stats = json.loads((trial/"per_video.json").read_text(encoding="utf8"))
    if not report["complete"]:
        raise ValueError("Transfer comparison is incomplete")
    write_summary(report, clip_stats)


if __name__ == "__main__":
    main()
