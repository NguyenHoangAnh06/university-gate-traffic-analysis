"""Read and verify the approved detection inputs without modifying them."""

import json

from torch.utils.data import ConcatDataset

from detection_data.dataset import DetectionDataset
from detection_data.sources import BDD, CLASSES, OUTPUT, VIS, groups, sha256
from detection_data.validate import validate_records
from p05.pipeline import RELEASE

MODEL = "retinanet_resnet50_fpn"


def datasets(*, include_riders=False):
    train = {name: DetectionDataset(name, "train", MODEL, include_riders=include_riders)
             for name in ("bdd100k", "visdrone2019")}
    val = {name: DetectionDataset(name, "val", MODEL, include_riders=include_riders) for name in train}
    return ConcatDataset(list(train.values())), val


def verify_artifacts():
    lock = OUTPUT / "build_manifest.json"
    if sha256(lock) != RELEASE:
        raise ValueError("The approved P04 data release hash differs from P05")
    hashes = json.loads(lock.read_text(encoding="utf-8"))["sha256"]
    names = {"class_mapping.json"}
    for dataset, split in groups():
        names.add(f"{dataset}/manifests/{split}.jsonl")
        names.add(f"{dataset}/annotations/{split}.jsonl.gz")
    references = {}
    for name in sorted(names):
        path = OUTPUT / name
        if sha256(path) != hashes[name]:
            raise ValueError(f"Locked artifact differs: {name}")
        references[name] = {"path": str(path), "sha256": hashes[name]}
    expected = {"classes": dict(enumerate(CLASSES)), "bdd100k": BDD, "visdrone2019": VIS}
    if json.loads((OUTPUT / "class_mapping.json").read_text(encoding="utf-8")) != json.loads(json.dumps(expected)):
        raise ValueError("Unexpected class mapping")
    return references


def verify_membership(config, *, full=False):
    references = verify_artifacts()
    include_riders = config.get("include_riders", False)
    train, val = datasets(include_riders=include_riders)
    image_counts = {source: len(part) for source, part in zip(val, train.datasets, strict=True)}
    val_counts = {source: len(part) for source, part in val.items()}
    if image_counts != config["train_images"] or val_counts != config["val_images"]:
        raise ValueError(f"Unexpected split sizes: train {image_counts}, val {val_counts}")
    result = {"release_sha256": RELEASE, "files": references, "train_images": image_counts,
              "validation_images": val_counts}
    if full:
        result["release_validation"] = validate_records()
        box_counts = {}
        for source, part in zip(val, train.datasets, strict=True):
            with part.annotations.open("rb") as stream:
                box_counts[source] = sum(len(part.read_annotation(stream, row)["positive_annotations"])
                                         for row in part.rows)
        if not include_riders and box_counts != config["train_gt"]:
            raise ValueError(f"Unexpected train GT counts: {box_counts}")
        result["train_gt"] = box_counts
    return train, val, result
