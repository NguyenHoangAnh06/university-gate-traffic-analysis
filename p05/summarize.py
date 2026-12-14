"""Create the comparison and epoch plots from the completed screening runs."""

import json
import os
from pathlib import Path


EXPERIMENTS = ("IG01", "IG02", "IG03")
CLASSES = ("pedestrian", "motorcycle", "car", "bus", "truck")
NEAR_TIE = 0.005  # metrics are fractions, so 0.005 is 0.5 AP points


def completed_run(directory, experiment):
    with (directory / "events.jsonl").open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream]
    initialization = next(row for row in events if row["event"] == "initialization")
    validation = list({row["epoch"]: row for row in events if row["event"] == "validation"}.values())
    training = list({row["epoch"]: row for row in events if row["event"] == "train_epoch"}.values())
    expected = list(range(1, 6))
    if initialization["experiment"] != experiment or initialization["seed"] != 42:
        raise ValueError(f"Wrong run identity in {directory}")
    if [row["epoch"] for row in validation] != expected or [row["epoch"] for row in training] != expected:
        raise ValueError(f"Incomplete or duplicate epoch results in {directory}")
    for epoch, trained, evaluated in zip(expected, training, validation, strict=True):
        if trained["updates"] != 1615 * epoch or evaluated["updates"] != trained["updates"]:
            raise ValueError(f"Wrong optimizer-update budget in {directory}, epoch {epoch}")
        if evaluated["metrics"]["all"]["images"] != 548:
            raise ValueError(f"Incomplete Validation in {directory}, epoch {epoch}")
    if not any(row["event"] == "completed" and row["updates"] == 8075 for row in events):
        raise ValueError(f"Missing completion marker in {directory}")
    best = max(validation, key=lambda row: row["metrics"]["all"]["mAP50_95"])
    for kind, epoch in (("best", best["epoch"]), ("latest", 5)):
        if not (directory / f"{kind}.pt").is_file() or not any(
            row["event"] == "checkpoint" and row["kind"] == kind and row["epoch"] == epoch for row in events
        ):
            raise ValueError(f"Missing {kind} checkpoint for epoch {epoch} in {directory}")
    return {"initialization": initialization, "training": training, "validation": validation,
            "best_epoch": best["epoch"], "best_metrics": best["metrics"]["all"],
            "training_seconds": sum(row["seconds"] for row in training),
            "peak_cuda_allocated_bytes": max(row["peak_cuda_allocated_bytes"] for row in training)}


def recommend(runs):
    scores = {name: run["best_metrics"]["mAP50_95"] for name, run in runs.items()}
    winner = max(scores, key=scores.get)
    close = [name for name in EXPERIMENTS if scores[winner] - scores[name] <= NEAR_TIE + 1e-12]
    # Simplicity order: original baseline, masking, then loss adaptation.
    return {"highest_map": winner, "selected": close[0], "within_threshold": close,
            "threshold_ap_points": 100 * NEAR_TIE,
            "delta_from_baseline_ap_points": {name: 100 * (score - scores["IG01"]) for name, score in scores.items()}}


def write_plots(runs, output):
    plot_cache = output / "matplotlib-cache"
    plot_cache.mkdir(exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(plot_cache)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for name, run in runs.items():
        training, validation = run["training"], run["validation"]
        epochs = [row["epoch"] for row in training]
        for axis, key in zip(axes.flat, ("total_loss", "classification_loss", "regression_loss"), strict=False):
            axis.plot(epochs, [row[key] for row in training], marker="o", label=name)
        scores = [100 * row["metrics"]["all"]["mAP50_95"] for row in validation]
        axes[1, 1].plot(epochs, scores, marker="o", label=name)
    titles = ("Tổng training loss", "Classification loss", "Regression loss", "Validation mAP50–95")
    for axis, title in zip(axes.flat, titles, strict=True):
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_xticks(range(1, 6))
        axis.grid(alpha=0.25)
        axis.legend()
    axes[1, 1].set_ylabel("Điểm AP")
    figure.savefig(output / "loss_and_map_by_epoch.png", dpi=160)
    plt.close(figure)


def format_metric(value):
    return "—" if value is None else f"{100 * value:.2f}"


def write_report(runs, choice, output):
    headers = ("Phương án", "Epoch best", "mAP50–95", "mAP50", "AP Small", "Precision", "Recall",
               *CLASSES, "Thời gian train (giờ)")
    lines = ["# P05 – Kết quả sàng lọc Ignore Region", "",
             "Seed 42, 5 epoch và 8.075 optimizer updates cho mỗi phương án. Mỗi epoch đánh giá đủ 548 ảnh Validation.",
             "Chỉ số trong bảng ở checkpoint best theo mAP50–95. AP, precision và recall tính theo thang 0–100.",
             "Thời gian train cộng từ các epoch và không gồm Validation hoặc lưu checkpoint.", "",
             "| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    fields = ("mAP50_95", "mAP50", "AP_small", "precision", "recall")
    for name, run in runs.items():
        metrics = run["best_metrics"]
        values = [name, str(run["best_epoch"]), *(format_metric(metrics[field]) for field in fields),
                  *(format_metric(metrics["AP_by_class"][label]) for label in CLASSES),
                  f'{run["training_seconds"] / 3600:.2f}']
        lines.append("| " + " | ".join(values) + " |")
    winner, selected = choice["highest_map"], choice["selected"]
    delta = choice["delta_from_baseline_ap_points"]
    baseline = runs["IG01"]["best_metrics"]
    method = runs[selected]["best_metrics"]
    selected_small = method["AP_small"]
    small_change = (f"AP Small của {selected} đổi {100 * (selected_small - baseline['AP_small']):+.2f} điểm so với IG01."
                    if selected_small is not None and baseline["AP_small"] is not None else "")
    rule = ("Ưu tiên phương án đơn giản hơn trong nhóm cách kết quả cao nhất tối đa 0,5 điểm AP."
            if len(choice["within_threshold"]) > 1 else "Phương án này đứng đầu ngoài khoảng chênh 0,5 điểm AP.")
    lines.extend(["", f"**Đề xuất {selected}.** {winner} có mAP50–95 cao nhất. {rule}",
                  f"Chênh lệch mAP50–95 so với IG01 là {delta['IG02']:+.2f} điểm cho IG02 và {delta['IG03']:+.2f} điểm cho IG03. {small_change}".strip(),
                  "Đây là kết quả sàng lọc từ một seed và cùng Validation dùng để chọn checkpoint. Mức ổn định giữa các lần chạy còn chưa biết.",
                  "", "[Biểu đồ loss và mAP](loss_and_map_by_epoch.png) · [Số liệu theo epoch](comparison.json)", ""])
    for name in runs:
        folder = f"../runs/{name}-seed42"
        lines.append(f"- {name} [latest]({folder}/latest.pt) · [best]({folder}/best.pt)")
    (output / "P05_SCREENING_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    config = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
    root = Path(config["storage"])
    output = root / "screening"
    output.mkdir(parents=True, exist_ok=True)
    runs = {name: completed_run(root / "runs" / f"{name}-seed42", name) for name in EXPERIMENTS}
    for key in ("manifest_sha256", "initialization_sha256", "config"):
        if any(run["initialization"][key] != runs["IG01"]["initialization"][key] for run in runs.values()):
            raise ValueError(f"Screening runs disagree on {key}")
    choice = recommend(runs)
    (output / "comparison.json").write_text(
        json.dumps({"runs": runs, "recommendation": choice}, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_plots(runs, output)
    write_report(runs, choice, output)


if __name__ == "__main__":
    main()
