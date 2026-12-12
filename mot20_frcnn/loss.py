"""Source-aware Faster R-CNN losses, composed with the existing IG03 adapters."""

import torch
from torch.nn import functional as F
from torchvision.models.detection.roi_heads import fastrcnn_loss

from detection_data.dataset import PROFILES
from detection_data.sources import CLASSES
from kaggle_baselines.ignore import IgnoreRoIHeads, IgnoreRPN
from kaggle_baselines.models import make_model as baseline_model, prepare_batch as baseline_batch

MODEL = "fasterrcnn_resnet50_fpn"
PEDESTRIAN_ID = CLASSES.index("pedestrian")
PEDESTRIAN_LABEL = PROFILES[MODEL].encode(PEDESTRIAN_ID)
SOURCES = ("bdd100k", "visdrone2019", "mot20")


class PositiveOnlyRPN(IgnoreRPN):
    def assign_targets_to_anchors(self, anchors, targets):
        self._positive_only = tuple(target.get("positive_only", False) for target in targets)
        return super().assign_targets_to_anchors(anchors, targets)

    def compute_loss(self, objectness, pred_bbox_deltas, labels, regression_targets):
        if not any(self._positive_only):
            return super().compute_loss(objectness, pred_bbox_deltas, labels, regression_targets)
        # Draw with the unchanged IG03 sampler, including on partially labelled images.
        sampled_pos, sampled_neg = self.fg_bg_sampler(labels)
        denominator = self._stock_count
        if denominator is None:
            denominator = torch.cat(sampled_pos + sampled_neg).sum().clamp_min(1)
        positive = torch.cat(sampled_pos).nonzero(as_tuple=True)[0]
        retained = torch.cat([p if partial else p | n for p, n, partial in
                              zip(sampled_pos, sampled_neg, self._positive_only, strict=True)])
        retained = retained.nonzero(as_tuple=True)[0]
        regression = F.smooth_l1_loss(pred_bbox_deltas[positive], torch.cat(regression_targets)[positive],
                                      beta=1 / 9, reduction="sum") / denominator
        object_loss = F.binary_cross_entropy_with_logits(objectness.flatten()[retained],
                        torch.cat(labels)[retained], reduction="sum") / denominator
        return object_loss, regression


class PositiveOnlyRoIHeads(IgnoreRoIHeads):
    def forward(self, features, proposals, image_shapes, targets=None):
        if not self.training or not any(target.get("positive_only", False) for target in targets):
            return super().forward(features, proposals, image_shapes, targets)

        proposals, _, labels, regression_targets = self.select_training_samples(proposals, targets)
        denominator = self._stock_count
        if denominator is None:
            denominator = max(1, sum(row.numel() for row in labels))
        keep = [label > 0 if target.get("positive_only", False) else torch.ones_like(label, dtype=torch.bool)
                for label, target in zip(labels, targets, strict=True)]
        proposals = [row[mask] for row, mask in zip(proposals, keep, strict=True)]
        labels = [row[mask] for row, mask in zip(labels, keep, strict=True)]
        regression_targets = [row[mask] for row, mask in zip(regression_targets, keep, strict=True)]
        pooled = self.box_roi_pool(features, proposals, image_shapes)
        logits, regression = self.box_predictor(self.box_head(pooled))
        if logits.shape[0]:
            classification, boxes = fastrcnn_loss(logits, regression, labels, regression_targets)
            scale = logits.shape[0] / denominator
            classification, boxes = classification * scale, boxes * scale
        else:
            # Empty slices give graph-connected zeros on ranks without eligible samples.
            classification, boxes = logits.sum(), regression.sum()
        return [], {"loss_classifier": classification, "loss_box_reg": boxes}


def make_model(config, *, pretrained=True):
    model = baseline_model(MODEL, config, pretrained=pretrained)
    model.rpn.__class__ = PositiveOnlyRPN
    model.roi_heads.__class__ = PositiveOnlyRoIHeads
    return model


def prepare_batch(batch, device, *, flip_probability=0.0):
    images, targets = baseline_batch(batch, device, flip_probability=flip_probability)
    for target, meta in zip(targets, batch[2], strict=True):
        row = meta["image"]
        source = row["dataset"]
        if source not in SOURCES or row["split"] != "train":
            raise ValueError(f"Unexpected training source or split: {source}/{row['split']}")
        if source == "mot20":
            # Check the host targets to avoid synchronization of a device assertion.
            if row.get("annotated_class_ids") != [PEDESTRIAN_ID]:
                raise ValueError("MOT20 must declare pedestrian-only supervision")
            if any(box["class_id"] != PEDESTRIAN_ID for box in meta["annotations"]["positive_annotations"]):
                raise ValueError("MOT20 contains a positive label outside its declared scope")
            target["positive_only"] = True
    return images, targets


def training_loss(model, batch, config, device):
    images, targets = prepare_batch(batch, device, flip_probability=config["horizontal_flip"])
    return sum(model(images, targets).values())
