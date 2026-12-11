"""Verify ranked D1 outputs and publish the paired A0/D1 AP table."""
import csv
import json
import subprocess
import sys
from pathlib import Path

from inventory_campusflow_test import OUT


def main():
    ranked = OUT/"d1_far_crop_all11/ranked"
    scripts = Path(__file__).resolve().parent
    control_root = OUT/"campusflow_final_predictions/a0_960_exploratory"
    control = json.loads((control_root/"average_precision.json").read_text())
    groups = ("all","day","dark")
    candidate = {group:json.loads((ranked/f"ap_{group}.json").read_text()) for group in groups}
    subprocess.run([sys.executable,str(scripts/"verify_d1_ranked.py")],check=True)
    summary = {}
    rows = []
    for group in groups:
        baseline = control[group]
        result = candidate[group]
        if result["model"] != "D1 ranked" or set(baseline["per_class"]) != set(result["per_class"]):
            raise ValueError(f"Unexpected AP input for {group}")
        summary[group] = {}
        for label in ("macro",*baseline["per_class"]):
            entry = {}
            for key in ("ap50","ap50_95"):
                before = baseline[f"m{key}"] if label == "macro" else baseline["per_class"][label][key]
                after = result[f"m{key}"] if label == "macro" else result["per_class"][label][key]
                pp = (after-before)*100
                entry[key] = dict(a0=before,d1=after,delta_pp=pp)
                rows.append(dict(group=group,detection_class=label,metric=key,a0=before,d1=after,delta_pp=pp))
            summary[group][label] = entry
        print(group,summary[group]["macro"],flush=True)
    temporary = ranked/"ap_comparison.tmp"
    with temporary.open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(ranked/"ap_comparison.csv")
    (ranked/"ap_comparison.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    subprocess.run([sys.executable,str(scripts/"summarize_campusflow_experiments.py")],check=True)


if __name__ == "__main__":
    main()
