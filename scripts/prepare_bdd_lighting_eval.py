"""Generate matching day and dark validation lists for COCO and fine-tuned models."""
import csv
import json
import os
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ["LOCALAPPDATA"]) / "CampusFlowMOT/bdd100k/pilot_4096_512"
OUT = PROJECT / "reports/finetune_bdd_pilot"
CLASSES = ["person", "motorcycle", "car", "bus", "truck"]
DARK = {"night", "dawn/dusk"}


def main():
    with (ROOT/"manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        val = [r for r in csv.DictReader(stream) if r["split"]=="val"]
    groups = {
        "day": [r for r in val if r["timeofday"]=="daytime"],
        "dark": [r for r in val if r["timeofday"] in DARK],
    }
    assert len(val)==512 and set(map(len,groups.values()))=={256}
    coco = list(YOLO(PROJECT.parent/"yolo26m.pt").names.values())
    inventory = {}
    for name, rows in groups.items():
        box_counts = Counter()
        for row in rows:
            paths = [ROOT/"images/val"/f"{row['image']}.jpg",
                     ROOT/"coco_control/images/val"/f"{row['image']}.jpg"]
            assert all(p.is_file() for p in paths),row["image"]
            for label in (ROOT/"labels/val"/f"{row['image']}.txt").read_text().splitlines():
                box_counts[CLASSES[int(label.split()[0])]]+=1
        inventory[name] = {"images":len(rows), "lighting":dict(Counter(r["timeofday"] for r in rows)), "boxes":dict(box_counts)}
        for root, classes in ((ROOT, CLASSES),(ROOT/"coco_control",coco)):
            listing=root/f"val_{name}.txt"
            listing.write_text("".join(f"./images/val/{r['image']}.jpg\n" for r in sorted(rows,key=lambda r:r["image"])),encoding="utf-8")
            (root/f"val_{name}.yaml").write_text(
                f"path: {root.as_posix()}\ntrain: images/val\nval: {listing.name}\nnames: {json.dumps(classes)}\n",
                encoding="utf-8")
    (OUT/"validation_lighting_counts.json").write_text(json.dumps(inventory,indent=2),encoding="utf-8")
    print(inventory)


if __name__=="__main__":
    main()
