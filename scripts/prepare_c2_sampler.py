"""Build equal-budget BDD sampling manifests for the C2 control and treatment."""
import csv
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from inventory_campusflow_test import OUT

SOURCE = Path(os.environ["LOCALAPPDATA"])/"CampusFlowMOT/bdd100k/pilot_4096_512"

BUS, TRUCK, CAR, MOTORCYCLE = 3, 4, 2, 1
MAX_REPLACEMENT_SHARE = .10
SEED = 42


def main():
    with (SOURCE/"manifest.csv").open(encoding="utf-8-sig",newline="") as stream:
        train = [row for row in csv.DictReader(stream) if row["split"] == "train"]
    classes = {}
    groups = defaultdict(list)
    for row in train:
        image = row["image"]
        if image in classes:
            raise ValueError(f"Duplicate training image {image}")
        labels = SOURCE/"labels"/"train"/f"{image}.txt"
        classes[image] = Counter(int(line.split()[0]) for line in labels.read_text().splitlines() if line.strip())
        if not (SOURCE/"images"/"train"/f"{image}.jpg").is_file():
            raise FileNotFoundError(image)
        groups[row["timeofday"]].append(image)

    rng = random.Random(SEED)
    replacements = {}
    for light, images in sorted(groups.items()):
        shuffled = sorted(images)
        rng.shuffle(shuffled)
        removable = [i for i in shuffled if not classes[i].keys() & {BUS,TRUCK,MOTORCYCLE}]
        positive = [i for i in shuffled if classes[i].keys() & {BUS,TRUCK}]
        positive.sort(key=lambda i: (bool(classes[i][BUS]), bool(classes[i][CAR] and classes[i][TRUCK])), reverse=True)
        count = min(int(len(images)*MAX_REPLACEMENT_SHARE),len(removable),len(positive))
        replacements.update(zip(removable[:count],positive[:count],strict=True))

    folder = OUT/"c2_sampler_bdd_dry_run"
    folder.mkdir(exist_ok=False)
    stats = {"seed":SEED,"max_replacement_share_per_lighting":MAX_REPLACEMENT_SHARE,
             "source_manifest":str(SOURCE/"manifest.csv"),"lighting":{}}
    with (folder/"paired_train_manifest.csv").open("w",encoding="utf-8",newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["slot","lighting","control_image","treatment_image"])
        for slot,row in enumerate(train):
            image = row["image"]
            writer.writerow([slot,row["timeofday"],image,replacements.get(image,image)])
    for light,images in sorted(groups.items()):
        alternate = [replacements.get(i,i) for i in images]
        assert len(alternate) == len(images)
        assert set(alternate) <= set(images)
        stats["lighting"][light] = {
            "slots":len(images),"replaced":sum(i in replacements for i in images),
            "control_box_counts":dict(sum((classes[i] for i in images),Counter())),
            "treatment_box_counts":dict(sum((classes[i] for i in alternate),Counter())),
        }
    (folder/"audit.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
