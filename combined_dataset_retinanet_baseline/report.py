"""Summarize the completed run from committed training and evaluation records."""

from datetime import datetime
import json
from pathlib import Path

from detection_data.sources import CLASSES

METRICS = (
    ("mAP50–95", "mAP50_95"), ("mAP50", "mAP50"), ("AP75", "AP75"), ("AP Small", "AP_small"),
    ("AP Medium", "AP_medium"), ("AP Large", "AP_large"), ("Precision", "precision"), ("Recall", "recall"),
)


def read_events(path):
    with path.open(encoding="utf-8") as stream:
        return list(map(json.loads, stream))


def table(header, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return [line(header), line(["---"] * len(header)), *(line(row) for row in rows)]


def number(value, *, scale=1, digits=2):
    return "—" if value is None else f"{scale * value:.{digits}f}".replace(".", ",")


def paired_metrics(metrics):
    values = [*metrics]
    keys = [key for _, key in METRICS]

    def mean(field):
        return None if None in field else sum(field) / len(field)

    result = {key: mean([r[key] for r in values]) for key in keys}
    result["AP_by_class"] = {name: mean([r["AP_by_class"][name] for r in values]) for name in CLASSES}
    return result


def plot(directory, updates, training, metrics, means):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = sorted(training)
    update_order = sorted(updates)
    fields = (("classification_loss", "Classification loss"), ("regression_loss", "Regression loss"),
              ("total_loss", "Total loss"))
    figure, axes = plt.subplots(3, 1, figsize=(10, 8), constrained_layout=True)
    for axis, (key, title) in zip(axes, fields, strict=True):
        axis.plot(update_order, [updates[i][key] for i in update_order], color="#22599b", alpha=.6)
        axis.scatter([training[i]["updates"] for i in epochs], [training[i][key] for i in epochs],
                     color="#ce6226", label="Trung bình epoch", zorder=3)
        axis.set_title(title)
        axis.set_xlabel("Optimizer updates")
        axis.grid(alpha=.2)
        axis.legend()
    figure.savefig(directory / "training_loss.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    for source, label in (("bdd100k", "BDD100K"), ("visdrone2019", "VisDrone")):
        axis.plot(epochs, [100 * metrics[i][source]["mAP50_95"] for i in epochs], marker="o", label=label)
    axis.plot(epochs, [100 * means[i] for i in epochs], marker="o", label="Trung bình hai nguồn")
    axis.set(xlabel="Epoch", ylabel="mAP50–95 (điểm)", xticks=epochs)
    axis.grid(alpha=.2)
    axis.legend()
    figure.savefig(directory / "validation_map.png", dpi=160)
    plt.close(figure)


def write_report(directory, config):
    events = read_events(directory / "events.jsonl")
    training = {r["epoch"]: r for r in events if r["event"] == "train_epoch"}
    updates = {r["updates"]: r for r in events if r["event"] == "update"}
    means = {r["epoch"]: r["mAP50_95"] for r in events if r["event"] == "validation_mean"}
    sources = tuple(config["val_images"])
    validation = {epoch: {} for epoch in training}
    baseline = {}
    val_seconds = {}
    for event in events:
        if event["event"] == "validation":
            validation[event["epoch"]][event["source"]] = event["metrics"]["all"]
            val_seconds[event["epoch"], event["source"]] = event["seconds"]
        if event["event"] == "ig03_validation":
            baseline[event["source"]] = event["metrics"]["all"]
            val_seconds["IG03", event["source"]] = event["seconds"]
    expected = set(range(1, config["epochs"] + 1))
    if set(training) != expected or set(means) != expected or set(baseline) != set(sources):
        raise ValueError("Report requires all official epochs and both IG03 evaluations")
    for epoch, metrics in validation.items():
        if {source: values["images"] for source, values in metrics.items()} != config["val_images"]:
            raise ValueError(f"Incomplete Validation for epoch {epoch}")
    best_epoch = max(sorted(means), key=means.__getitem__)
    ordered = sorted(training)
    best = validation[best_epoch]
    best_mean = paired_metrics(best.values())
    baseline_mean = paired_metrics(baseline.values())
    actual = {source: sum(r["source_images"][source] for r in training.values()) for source in sources}
    ig03 = next(r for r in reversed(events) if r["event"] == "ig03_validation")
    original_ig03 = next(r["metrics"]["all"] for r in read_events(Path(config["ig03_events"]))
                         if r["event"] == "validation" and r["epoch"] == ig03["epoch"])
    resource_path = directory.parent / "resources.jsonl"
    # The monitor may still be appending. Read only records that end in a newline.
    resource_lines = resource_path.read_bytes().split(b"\n")[:-1]
    resources = [r for r in map(json.loads, resource_lines) if r["stage"] == "train"]
    peak_allocated = max(r["peak_cuda_allocated_bytes"] for r in training.values()) / 1024**3
    timing = {
        "train_hours": sum(r["seconds"] for r in training.values()) / 3600,
        "validation_hours": sum(val_seconds[i, source] for i in ordered for source in sources) / 3600,
        "ig03_evaluation_hours": sum(val_seconds["IG03", source] for source in sources) / 3600,
    }
    if events[0].get("timestamp") and events[-1].get("timestamp"):
        timing["elapsed_hours"] = (datetime.fromisoformat(events[-1]["timestamp"])
                                   - datetime.fromisoformat(events[0]["timestamp"])).total_seconds() / 3600
    score = number(best_mean["mAP50_95"], scale=100)
    lines = [
        "# Combined Dataset Training – RetinaNet Baseline", "",
        f"Checkpoint tốt nhất ở epoch **{best_epoch}**, đạt mAP50–95 trung bình hai nguồn **{score}**. "
        f"Lượt huấn luyện hoàn tất {len(training)} epoch và {training[ordered[-1]]['updates']:,} optimizer updates.", "",
        "RetinaNet-ResNet50-FPN khởi tạo từ COCO với head 5 lớp, seed 42, BF16, batch 1, tích lũy gradient 4, "
        "kích thước 800/1333, SGD và warmup 500 updates trước khi giảm cosine. "
        "Learning rate tối đa 0,0005, horizontal flip 0,5 và gradient clipping tắt. "
        "Natural Sampling xáo trộn toàn bộ Train trước mỗi epoch. Ignore Loss áp dụng cho background anchor "
        "có tâm trong vùng Ignore hợp lệ của VisDrone. BDD100K dùng hộp Ignore rỗng.", "",
        f"Tổng lượt ảnh Train đã xử lý là **{sum(actual.values()):,}**, gồm "
        f"**{actual['bdd100k']:,} BDD100K** và **{actual['visdrone2019']:,} VisDrone**. "
        "Mỗi epoch duyệt đủ 75.895 ảnh và xử lý nhóm tích lũy cuối có 3 ảnh.", "",
        "## Kết quả ở checkpoint tốt nhất", "",
        "Chỉ số dùng thang 0–100. Cột Trung bình là trung bình cộng chỉ số trên hai nguồn. "
        "Precision và recall ở IoU 0,50 với ngưỡng score 0,25.", "",
    ]
    comparisons = [("BDD100K", best["bdd100k"], baseline["bdd100k"]),
                   ("VisDrone", best["visdrone2019"], baseline["visdrone2019"]),
                   ("Trung bình", best_mean, baseline_mean)]
    lines += table(("Chỉ số", "BDD100K", "VisDrone", "Trung bình"), [
        (label, *(number(result[key], scale=100) for _, result, _ in comparisons)) for label, key in METRICS
    ])
    lines += ["", "## AP50–95 theo lớp", ""]
    lines += table(("Lớp", "BDD100K", "VisDrone", "Trung bình"), [
        (label, *(number(result["AP_by_class"][label], scale=100) for _, result, _ in comparisons))
        for label in CLASSES
    ])
    lines += ["", "## Diễn biến theo epoch", ""]
    lines += table(("Epoch", "Train loss", "mAP50–95 BDD100K", "mAP50–95 VisDrone", "Trung bình",
                    "Background anchor bỏ qua"), [
        (i, number(training[i]["total_loss"], digits=4),
         *(number(validation[i][source]["mAP50_95"], scale=100) for source in sources),
         number(means[i], scale=100), f"{training[i]['removed_background_anchors']:,}") for i in ordered
    ])
    loss = [training[i]["total_loss"] for i in ordered]
    lines += [
        "", f"Train loss trung bình từ {number(loss[0], digits=4)} ở epoch đầu đến "
        f"{number(loss[-1], digits=4)} ở epoch cuối. Khoảng loss trung bình theo cửa sổ 25 updates "
        f"là {number(min(r['total_loss'] for r in updates.values()), digits=4)}–"
        f"{number(max(r['total_loss'] for r in updates.values()), digits=4)}.", "",
        "## So sánh với IG03", "",
        f"Checkpoint IG03 epoch {ig03['epoch']} được đánh giá lại trên cả hai Validation bằng cùng giao thức. "
        f"IG03 huấn luyện trên 6.458 ảnh VisDrone mỗi epoch và {ig03['updates']:,} updates. "
        f"Lượt combined dùng 75.895 ảnh mỗi epoch và {training[ordered[-1]]['updates']:,} updates. "
        "Chênh lệch đo được phản ánh cả thay đổi dữ liệu và ngân sách huấn luyện.", "",
        f"mAP50–95 VisDrone trong log P05 ban đầu là "
        f"**{number(original_ig03['mAP50_95'], scale=100)}**. Bảng dùng số đo lại của checkpoint IG03.", "",
    ]
    lines += table(("Nguồn", "mAP50–95 IG03", "mAP50–95 combined", "Chênh lệch điểm"), [
        (source, number(base["mAP50_95"], scale=100), number(result["mAP50_95"], scale=100),
         f"{100 * (result['mAP50_95'] - base['mAP50_95']):+.2f}".replace(".", ","))
        for source, result, base in comparisons
    ])
    lines += [
        "", "## Thời gian, tài nguyên và hạn chế", "",
        f"Thời gian các epoch train **{number(timing['train_hours'])} giờ**, Validation combined "
        f"**{number(timing['validation_hours'])} giờ**, đánh giá checkpoint IG03 "
        f"**{number(timing['ig03_evaluation_hours'])} giờ**. Đỉnh VRAM PyTorch cấp phát khi train "
        f"**{number(peak_allocated)} GiB**.", "",
    ]
    if "elapsed_hours" in timing:
        lines += [f"Tổng thời gian từ lúc bắt đầu ghi log chính thức đến khi có mô hình và toàn bộ số liệu "
                  f"là **{number(timing['elapsed_hours'])} giờ**.", ""]
    for key, title, divisor, metric in (
        ("physical_available_bytes", "RAM trống thấp nhất", 1024**3, min),
        ("gpu_used_mib", "VRAM sử dụng cao nhất theo nvidia-smi", 1024, max),
        ("free_c_bytes", "Dung lượng trống thấp nhất ổ C", 1024**3, min),
        ("free_d_bytes", "Dung lượng trống thấp nhất ổ D", 1024**3, min),
    ):
        values = [sample[key] for sample in resources if key in sample]
        if values:
            lines.append(f"- {title} **{number(metric(values) / divisor)} GiB**.")
    errors = [r for r in events if r["event"] == "stopped"]
    resumes = [r for r in events if r["event"] == "restored_checkpoint"]
    lines += [""]
    if errors:
        lines += ["Các lần dừng được ghi trong log.", ""]
        lines += [f"- Update {r['updates']:,} · {r['reason']}" for r in errors]
    else:
        lines += ["Lượt chính thức không ghi lần dừng do lỗi hoặc NaN/Inf."]
    if resumes:
        lines += ["", "Các mốc khôi phục.", ""]
        lines += [f"- Update {r['updates']:,} · `{Path(r['path']).name}`" for r in resumes]
    lines += [
        "", "BDD100K chiếm khoảng 91,49% ảnh Train. Kết quả dựa trên một seed và dùng Validation để chọn "
        "checkpoint. Test được giữ riêng. Các hướng có thể khảo sát sau gồm độ ổn định qua nhiều seed "
        "và tác động của tỷ lệ sampling theo nguồn.", "",
        "[Configuration](configuration.json) · [Manifest references](manifest_references.json) · "
        "[Kiểm thử](../preflight/pytest.log) · [CUDA smoke](../preflight/cuda_smoke/result.json) · "
        "[Log](events.jsonl) · [Tài nguyên](../resources.jsonl) · [Số liệu](validation_metrics.json) · "
        "[Biểu đồ loss](training_loss.png) · [Biểu đồ mAP](validation_map.png) · "
        "[Best](best.pt) · [Latest](latest.pt) · [Recovery](recovery.pt)", "",
    ]
    data = dict(best_epoch=best_epoch, combined_by_epoch=validation, combined_mAP50_95_mean=means,
                best_mean_metrics=best_mean, ig03=baseline, ig03_mean_metrics=baseline_mean,
                ig03_original_visdrone=original_ig03, timing=timing)
    (directory / "validation_metrics.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                                                       encoding="utf-8")
    plot(directory, updates, training, validation, means)
    (directory / "COMBINED_DATASET_RETINANET_BASELINE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
