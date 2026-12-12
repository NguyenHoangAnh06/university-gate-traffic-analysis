"""Create baseline models and preserve the P05 prediction protocol."""
import json
from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.detection import (
    FCOS_ResNet50_FPN_Weights, FasterRCNN_ResNet50_FPN_Weights, SSD300_VGG16_Weights,
    fasterrcnn_resnet50_fpn, fcos_resnet50_fpn, ssd300_vgg16,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.fcos import FCOSClassificationHead
from torchvision.models.detection.ssd import SSDClassificationHead

from detection_data.dataset import PROFILES
from detection_data.sources import sha256
from p05.model import IgnoreTransform
from p05.pipeline import prepared_batch
from kaggle_baselines.ignore import IgnoreFCOSHead, IgnoreRoIHeads, IgnoreRPN, IgnoreSSD

ROOT = Path(__file__).resolve().parent
SHARED = json.loads((ROOT / "configs" / "retinanet_reference.json").read_text())
KEYS = ("score_threshold", "nms_threshold", "max_detections", "topk_candidates", "operating_score")
PROTOCOL = {key: SHARED[key] for key in KEYS}
WEIGHTS = {"sliding_window": ResNet18_Weights.IMAGENET1K_V1, "ssd300_vgg16": SSD300_VGG16_Weights.COCO_V1,
           "fcos_resnet50_fpn": FCOS_ResNet50_FPN_Weights.COCO_V1,
           "fasterrcnn_resnet50_fpn": FasterRCNN_ResNet50_FPN_Weights.COCO_V1}


def load_config(name):
    return dict(SHARED, **json.loads((ROOT / "configs" / f"{name}.json").read_text()))


def configure_weights(name, directory):
    directory = Path(directory)
    manifest = json.loads((directory / "sha256.json").read_text())
    filename = WEIGHTS[name].url.rsplit("/", 1)[-1]
    path = directory / "checkpoints" / filename
    actual = sha256(path)
    if actual != manifest[filename] or not actual.startswith(filename.rsplit("-", 1)[-1].split(".")[0]):
        raise ValueError(f"Pretrained weight checksum mismatch: {path}")
    torch.hub.set_dir(str(directory))
    return {"file": filename, "sha256": actual, "url": WEIGHTS[name].url}


def make_model(name, config, *, pretrained=True):
    num_classes = PROFILES[name].num_classes
    weights = WEIGHTS[name] if pretrained else None
    layers = config["trainable_backbone_layers"] if pretrained else None
    if name == "sliding_window":
        model = resnet18(weights=weights)
        if pretrained:
            for layer in (model.conv1, model.bn1, model.layer1):
                layer.requires_grad_(False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    limits = dict(score_thresh=PROTOCOL["score_threshold"], nms_thresh=PROTOCOL["nms_threshold"],
                  detections_per_img=PROTOCOL["max_detections"], topk_candidates=PROTOCOL["topk_candidates"])
    size = dict(min_size=config["min_size"], max_size=config["max_size"]) if name != "ssd300_vgg16" else {}
    if name == "ssd300_vgg16":
        model = ssd300_vgg16(weights=weights, weights_backbone=None, trainable_backbone_layers=layers, **limits)
        # The six SSD feature levels retain their pretrained box regressors.
        channels = [layer.in_channels for layer in model.head.classification_head.module_list]
        model.head.classification_head = SSDClassificationHead(
            channels, model.anchor_generator.num_anchors_per_location(), num_classes)
        model.__class__ = IgnoreSSD
    elif name == "fcos_resnet50_fpn":
        model = fcos_resnet50_fpn(weights=weights,
                                weights_backbone=None, trainable_backbone_layers=layers,
                                **size, **limits)
        head = model.head
        old = head.classification_head
        anchors_per_point = model.anchor_generator.num_anchors_per_location()[0]
        head.classification_head = FCOSClassificationHead(model.backbone.out_channels, anchors_per_point, num_classes)
        head.classification_head.conv = old.conv
        head.__class__ = IgnoreFCOSHead
    elif name == "fasterrcnn_resnet50_fpn":
        model = fasterrcnn_resnet50_fpn(weights=weights, weights_backbone=None,
            trainable_backbone_layers=layers, **size,
            box_score_thresh=limits["score_thresh"], box_nms_thresh=limits["nms_thresh"],
            box_detections_per_img=limits["detections_per_img"], rpn_post_nms_top_n_test=limits["topk_candidates"])
        model.roi_heads.box_predictor = FastRCNNPredictor(
            model.roi_heads.box_predictor.cls_score.in_features, num_classes)
        model.rpn.__class__ = IgnoreRPN
        model.roi_heads.__class__ = IgnoreRoIHeads
    else:
        raise ValueError(f"Unknown model: {name}")
    model.transform = IgnoreTransform(model.transform, "IG03")
    return model


def prepare_batch(batch, device, *, flip_probability=0.0):
    return prepared_batch(batch, device, flip_probability=flip_probability, training=bool(flip_probability))
