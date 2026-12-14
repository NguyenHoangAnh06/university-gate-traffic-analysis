"""Training-only IG03 adapters for the Torchvision detectors."""
import torch
from torch.nn import functional as F
from torchvision.models.detection._utils import Matcher
from torchvision.models.detection.fcos import FCOSHead
from torchvision.models.detection.roi_heads import RoIHeads, fastrcnn_loss
from torchvision.models.detection.rpn import RegionProposalNetwork
from torchvision.models.detection.ssd import SSD

from p05.model import background_inside


def ignored_background(boxes, background, target):
    if not target["ignore_boxes"].numel():
        return torch.zeros_like(background)
    matched = torch.where(background, Matcher.BELOW_LOW_THRESHOLD, Matcher.BETWEEN_THRESHOLDS)
    return background_inside(boxes, matched, target["ignore_boxes"])


def stock_sample_count(labels, sampler):
    """Count the stock sampler's pre-Ignore budget without consuming RNG."""
    limit = sampler.batch_size_per_image
    counts = []
    for row in labels:
        positive = (row > 0).sum().clamp(max=int(limit * sampler.positive_fraction))
        negative = (row == 0).sum().minimum(limit - positive)
        counts.append(positive + negative)
    return torch.stack(counts).sum().clamp_min(1)


class IgnoreSSD(SSD):
    def compute_loss(self, targets, head_outputs, anchors, matched_idxs):
        ignored = torch.stack([ignored_background(boxes, match < 0, target)
                               for target, boxes, match in zip(targets, anchors, matched_idxs, strict=True)])
        if not ignored.any():
            return super().compute_loss(targets, head_outputs, anchors, matched_idxs)

        cls_logits = head_outputs["cls_logits"]
        regression = head_outputs["bbox_regression"]
        labels = torch.zeros(cls_logits.shape[:2], device=cls_logits.device, dtype=torch.long)
        bbox_losses = []
        foreground = torch.stack([match >= 0 for match in matched_idxs])
        for i, (target, boxes, match, positive) in enumerate(
                zip(targets, anchors, matched_idxs, foreground, strict=True)):
            gt = match[positive]
            labels[i, positive] = target["labels"][gt]
            encoded = self.box_coder.encode_single(target["boxes"][gt], boxes[positive])
            bbox_losses.append(F.smooth_l1_loss(regression[i, positive], encoded, reduction="sum"))

        cls_loss = F.cross_entropy(cls_logits.flatten(0, 1), labels.flatten(), reduction="none").view_as(labels)
        ranks = cls_loss.masked_fill(foreground | ignored, -torch.inf).argsort(
            dim=1, descending=True).argsort(dim=1)
        negative = ranks < self.neg_to_pos_ratio * foreground.sum(1, keepdim=True)
        # Preserve the stock selection for unaffected images in a mixed batch.
        eligible = ~ignored & (~foreground | ~ignored.any(dim=1, keepdim=True))
        normalizer = max(1, foreground.sum().item())
        return {"bbox_regression": torch.stack(bbox_losses).sum() / normalizer,
                "classification": (cls_loss[foreground].sum() + cls_loss[negative & eligible].sum()) / normalizer}


class IgnoreFCOSHead(FCOSHead):
    def compute_loss(self, targets, head_outputs, anchors, matched_idxs):
        ignored = [ignored_background(boxes, match < 0, target)
                   for target, boxes, match in zip(targets, anchors, matched_idxs, strict=True)]
        if not any(mask.any() for mask in ignored):
            return super().compute_loss(targets, head_outputs, anchors, matched_idxs)

        # Stock FCOS reduces over the batch and normalizes by its total foreground.
        # Use its loss on the retained points in a single logical image. Offsets
        # recover the original GT association, including mixed empty/nonempty GT.
        valid = ~torch.stack(ignored)
        offset = 0
        matches = []
        for target, match, keep in zip(targets, matched_idxs, valid, strict=True):
            matches.append(torch.where(match >= 0, match + offset, match)[keep])
            offset += len(target["labels"])
        merged = {key: torch.cat([target[key] for target in targets]) for key in ("boxes", "labels")}
        outputs = {key: value[valid].unsqueeze(0) for key, value in head_outputs.items()}
        return super().compute_loss([merged], outputs, [torch.stack(anchors)[valid]], [torch.cat(matches)])


class IgnoreRPN(RegionProposalNetwork):
    def assign_targets_to_anchors(self, anchors, targets):
        labels, matched_boxes = super().assign_targets_to_anchors(anchors, targets)
        masks = [ignored_background(boxes, assigned == 0, target)
                 for boxes, assigned, target in zip(anchors, labels, targets, strict=True)]
        self._stock_count = None
        if any(mask.any() for mask in masks):
            self._stock_count = stock_sample_count(labels, self.fg_bg_sampler)
            for assigned, mask in zip(labels, masks, strict=True):
                assigned[mask] = -1
        return labels, matched_boxes

    def compute_loss(self, objectness, pred_bbox_deltas, labels, regression_targets):
        if not any((assigned >= 0).any() for assigned in labels):
            return objectness.flatten()[:0].sum(), pred_bbox_deltas.flatten()[:0].sum()
        cls, regression = super().compute_loss(objectness, pred_bbox_deltas, labels, regression_targets)
        if self._stock_count is not None:
            scale = stock_sample_count(labels, self.fg_bg_sampler) / self._stock_count
            cls, regression = cls * scale, regression * scale
        return cls, regression


class IgnoreRoIHeads(RoIHeads):
    def select_training_samples(self, proposals, targets):
        self._stock_count = None
        if not any(target["ignore_boxes"].numel() for target in targets):
            return super().select_training_samples(proposals, targets)

        self.check_targets(targets)
        gt_boxes = [target["boxes"].to(proposals[0].dtype) for target in targets]
        proposals = self.add_gt_proposals(proposals, gt_boxes)
        matched, labels = self.assign_targets_to_proposals(proposals, gt_boxes, [t["labels"] for t in targets])
        masks = [ignored_background(boxes, assigned == 0, target)
                 for boxes, assigned, target in zip(proposals, labels, targets, strict=True)]
        if any(mask.any() for mask in masks):
            self._stock_count = stock_sample_count(labels, self.fg_bg_sampler)
            for assigned, mask in zip(labels, masks, strict=True):
                assigned[mask] = -1

        sampled = self.subsample(labels)
        proposals = [boxes[index] for boxes, index in zip(proposals, sampled, strict=True)]
        matched = [match[index] for match, index in zip(matched, sampled, strict=True)]
        labels = [assigned[index] for assigned, index in zip(labels, sampled, strict=True)]
        regression_gt = [(boxes if boxes.numel() else boxes.new_zeros((1, 4)))[match]
                         for boxes, match in zip(gt_boxes, matched, strict=True)]
        return proposals, matched, labels, self.box_coder.encode(regression_gt, proposals)

    def forward(self, features, proposals, image_shapes, targets=None):
        if not self.training or not any(target["ignore_boxes"].numel() for target in targets):
            return super().forward(features, proposals, image_shapes, targets)
        proposals, _, labels, regression_targets = self.select_training_samples(proposals, targets)
        pooled = self.box_roi_pool(features, proposals, image_shapes)
        logits, regression = self.box_predictor(self.box_head(pooled))
        if logits.shape[0]:
            cls_loss, box_loss = fastrcnn_loss(logits, regression, labels, regression_targets)
            if self._stock_count is not None:
                scale = logits.shape[0] / self._stock_count
                cls_loss, box_loss = cls_loss * scale, box_loss * scale
        else:
            cls_loss, box_loss = logits.sum(), regression.sum()
        return [], {"loss_classifier": cls_loss, "loss_box_reg": box_loss}
