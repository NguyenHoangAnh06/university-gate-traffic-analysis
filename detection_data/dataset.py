"""Dataset readers for P04. These adapters only decode images and convert labels."""

import gzip
import json
from dataclasses import dataclass

from detection_data.sources import OUTPUT, ROOT


@dataclass(frozen=True)
class LabelProfile:
    num_classes: int
    foreground_start: int
    background_label: int | None

    def encode(self, class_id):
        if not 0 <= class_id < 5:
            raise ValueError(f"Invalid detection class: {class_id}")
        return class_id + self.foreground_start

    def decode(self, model_label):
        class_id = model_label - self.foreground_start
        if not 0 <= class_id < 5:
            raise ValueError(f"Not a foreground label for this head: {model_label}")
        return class_id


# Dense sigmoid heads index the logits directly. These profiles apply to the
# project five-class heads planned for fine-tuning, never to original COCO heads.
PROFILES = {
    "sliding_window": LabelProfile(6, 0, 5),
    "ssd300_vgg16": LabelProfile(6, 1, 0),
    "retinanet_resnet50_fpn": LabelProfile(5, 0, None),
    "fcos_resnet50_fpn": LabelProfile(5, 0, None),
    "fasterrcnn_resnet50_fpn": LabelProfile(6, 1, 0),
}

ADDITIONAL_PEDESTRIAN_LABELS = {"bdd100k": "rider", "visdrone2019": "people"}


def manifest_rows(dataset, split, processed_root=OUTPUT):
    with (processed_root / dataset / f"manifests/{split}.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def annotation_record(stream, row):
    offset, length = row["annotation_offset"], row["annotation_length"]
    if offset is None:
        return None
    stream.seek(offset)
    record = json.loads(gzip.decompress(stream.read(length)))
    if record["image_id"] != row["image_id"]:
        raise ValueError(f"Annotation index does not match {row['image_id']}")
    return record


def torchvision_target(row, annotation, profile):
    import torch

    if annotation is None:
        return None
    positives = annotation["positive_annotations"]
    boxes = torch.tensor([a["bbox_xyxy"] for a in positives], dtype=torch.float32).reshape(-1, 4)
    dims = boxes[:, 2:] - boxes[:, :2]
    return {
        "boxes": boxes,
        "labels": torch.tensor([profile.encode(a["class_id"]) for a in positives], dtype=torch.int64),
        "image_id": torch.tensor(row["numeric_image_id"], dtype=torch.int64),
        "area": dims.prod(dim=1),
        "iscrowd": torch.zeros(len(positives), dtype=torch.int64),
    }


class DetectionDataset:
    """Return (unresized RGB tensor, model target or None, separate metadata).

    One instance represents one dataset and one split. An unlabeled official test
    row yields None for the target. Exclusions are never supplied as negatives.
    """

    def __init__(self, dataset, split, model, processed_root=OUTPUT, project_root=ROOT,
                 *, include_riders=False):
        if model == "sliding_window":
            raise ValueError("Use window_context for future patch preparation")
        self.profile = PROFILES[model]
        self.additional_pedestrian_label = ADDITIONAL_PEDESTRIAN_LABELS.get(dataset) if include_riders else None
        self.project_root = project_root
        self.annotations = processed_root / dataset / f"annotations/{split}.jsonl.gz"
        self.rows = [row for row in manifest_rows(dataset, split, processed_root) if row["included_in_split"]]

    def __len__(self):
        return len(self.rows)

    def read_annotation(self, stream, row):
        annotation = annotation_record(stream, row)
        label = self.additional_pedestrian_label
        if annotation is None or label is None:
            return annotation

        other = []
        for box in annotation["other_annotations"]:
            if box["source_class_name"] == label:
                pedestrian = {key: value for key, value in box.items() if key != "other_kind"}
                pedestrian["class_id"] = 0
                annotation["positive_annotations"].append(pedestrian)
            else:
                other.append(box)
        annotation["other_annotations"] = other
        return annotation

    def __getitem__(self, index):
        import numpy as np
        import torch
        from PIL import Image

        row = self.rows[index]
        with self.annotations.open("rb") as stream:
            annotation = self.read_annotation(stream, row)
        with Image.open(self.project_root / row["source_image_path"]) as source:
            image = torch.from_numpy(np.array(source.convert("RGB"), copy=True)).permute(2, 0, 1)
        if tuple(image.shape[1:]) != (row["height"], row["width"]):
            raise ValueError(f"Image dimensions do not match {row['image_id']}")
        target = torchvision_target(row, annotation, self.profile)
        return image.to(torch.float32).div_(255), target, {"image": row, "annotations": annotation}


def detection_collate(batch):
    images, targets, metadata = zip(*batch)
    return list(images), list(targets), list(metadata)


def window_context(dataset, split, processed_root=OUTPUT):
    """Expose image identity and the metadata needed for future window sampling."""
    with (processed_root / dataset / f"annotations/{split}.jsonl.gz").open("rb") as stream:
        for row in manifest_rows(dataset, split, processed_root):
            if not row["included_in_split"]:
                continue
            annotation = annotation_record(stream, row)
            yield {"image": row, "annotations": annotation,
                   "has_ground_truth": annotation is not None,
                   "background_requires_window_checks": annotation is not None and bool(
                       annotation["positive_annotations"] or annotation["ignore_regions"]
                       or annotation["invalid_annotations"]
                       or any(item["other_kind"] != "known_out_of_scope"
                              for item in annotation["other_annotations"])),
                   "background_class_id": PROFILES["sliding_window"].background_label}
