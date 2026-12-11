"""Publish the comparison of completed runs on the CampusFlow benchmark."""
import csv
import json

from inventory_campusflow_test import OUT

GROUPS = ("all","day","dark")


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    root = OUT/"d1_far_crop_all11"
    d1 = {r["group"]:r for r in read_csv(root/"summary.csv")
          if r["method"] == "D1" and r["detection_class"] == "all"}
    rows = []
    b3 = OUT/"campusflow_final_predictions/b3_960_exploratory"
    runs = ["A0","B1","B2"]
    if all((b3/name).is_file() for name in ("operating_metrics.csv","average_precision.json")):
        runs.append("B3")
    for run in (*runs,"D1"):
        if run == "D1":
            ap = {}
            for group in GROUPS:
                path = root/"ranked"/f"ap_{group}.json"
                if group == "dark" and not path.exists():
                    path = root/"ranked/ap_preview_dark/D1.json"
                if path.exists():
                    ap[group] = json.loads(path.read_text())
        else:
            folder = OUT/"campusflow_final_predictions"/f"{run.lower()}_960_exploratory"
            metrics = read_csv(folder/"operating_metrics.csv")
            ap = json.loads((folder/"average_precision.json").read_text())
        for group in GROUPS:
            if run == "D1":
                row = {key:float(d1[group][key]) for key in ("precision","recall","f1")}
            else:
                subset = [r for r in metrics if r["group"] == group]
                tp,fp,fn = (sum(int(r[k]) for r in subset) for k in ("tp","fp","fn"))
                row = dict(precision=tp/(tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn))
            rows.append(dict(model=run,group=group,**row,map50=ap.get(group,{}).get("map50"),
                             map50_95=ap.get(group,{}).get("map50_95")))

    with (OUT/"campusflow_experiments.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    labels = {"all":"Toàn bộ","day":"Sáng","dark":"Tối"}

    def metric(value):
        return "Đang chấm" if value is None else f"{100*value:.2f}%".replace(".",",")

    table = ["# So sánh các nhánh trên CampusFlow", "",
             "A0 là YOLO26m gốc. B1 dùng BDD100K, B2 dùng BDD100K + VisDrone và D1 dùng A0 thêm crop.",
             "Cùng 11 video, 21.927 frame có ROI, nhãn reviewed25 và năm lớp. F1 dùng ngưỡng đã khóa của từng model.", "",
             "| Nhóm | Model | Precision | Recall | F1 | mAP50–95 |",
             "|---|---|---:|---:|---:|---:|"]
    if "B3" in runs:
        table[3] += " B3 dùng BDD100K + R-LiViT RGB và là lượt thăm dò sau khi chưa đạt tiêu chí dev."
    for group in GROUPS:
        for row in rows:
            if row["group"] == group:
                cells = [labels[group],row["model"],
                         *(metric(row[k]) for k in ("precision","recall","f1","map50_95"))]
                table.append("| "+" | ".join(cells)+" |")
    table.extend(["","Tốc độ từ đọc ảnh đến serialize box: A0 11,74 FPS, D1 5,97 FPS trên 528 frame mỗi model.",
                  "", "[CSV đầy đủ](campusflow_experiments.csv) · [Phân tích D1](d1_far_crop_all11/RESULTS.md) · [Tiến độ plan](PLAN_PROGRESS.md)", ""])
    (OUT/"CAMPUSFLOW_COMPARISON.md").write_text("\n".join(table),encoding="utf-8")


if __name__ == "__main__":
    main()
