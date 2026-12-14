"""CPU regression checks for baseline Ignore, data and resumable training."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset
from torchvision.models.detection.fcos import FCOSHead
from torchvision.models.detection.rpn import RegionProposalNetwork
from torchvision.models.detection.ssd import SSD

from detection_data.dataset import PROFILES
from detection_data.sources import OUTPUT
from kaggle_baselines.data import ImageRoots, reader
from kaggle_baselines.models import load_config, make_model, prepare_batch
from kaggle_baselines.runtime import load
from kaggle_baselines.train import EpochOrder, newest_checkpoint, run, validate, validate_item
from kaggle_baselines.windows import image_patches, patch_labels

NAME = "sliding_window"
CPU = torch.device("cpu")


class Baselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.anchors = torch.tensor([[0, 0, 8, 8], [2, 2, 6, 6], [10, 10, 14, 14],
                                     [20, 20, 24, 24], [30, 30, 34, 34]], dtype=torch.float32)
        self.match = torch.tensor([0, -1, -1, -1, -1])
        self.region = torch.tensor([[0, 0, 12, 12]])
        self.target = dict(boxes=self.anchors[:1], labels=torch.tensor([1]),
                           ignore_boxes=self.region[:0])

    def test_reader_and_flip_resize(self):
        for name in (NAME, "ssd300_vgg16", "fcos_resnet50_fpn", "fasterrcnn_resnet50_fpn"):
            dataset = reader("visdrone2019", "val", name, OUTPUT, ImageRoots.local())
            image, target, meta = dataset[0]
            profile = PROFILES[name]
            originals = meta["annotations"]["positive_annotations"]
            self.assertEqual([profile.decode(x) for x in target["labels"].tolist()],
                             [item["class_id"] for item in originals])
            self.assertEqual(image.shape[-1], meta["image"]["width"])
        model = make_model("ssd300_vgg16", load_config("ssd300_vgg16"), pretrained=False)
        image = torch.rand(3, 40, 80)
        meta = {"annotations": {"ignore_regions": [{"bbox_xyxy": [1, 2, 4, 6]}]}}
        imgs, targets = prepare_batch(([image], [self.target], [meta]), CPU, flip_probability=1)
        self.assertTrue(torch.equal(imgs[0], image.flip(-1)))
        torch.testing.assert_close(targets[0]["ignore_boxes"], torch.tensor([[76., 2., 79., 6.]]))
        _, resized = model.transform(imgs, targets)
        torch.testing.assert_close(resized[0]["ignore_boxes"], torch.tensor([[285., 15., 296.25, 45.]]))
        torch.testing.assert_close(resized[0]["boxes"], torch.tensor([[270., 0., 300., 60.]]))

    def test_ssd_stock_and_hard_negative_mining(self):
        model = make_model("ssd300_vgg16", load_config("ssd300_vgg16"), pretrained=False)
        logits = torch.tensor([[[1., 2.], [-4., 4.], [0., 2.], [0., 1.], [0., -1.]]], requires_grad=True)
        outputs = dict(cls_logits=logits, bbox_regression=torch.zeros(1, 5, 4, requires_grad=True))
        args = (outputs, [self.anchors], [self.match])
        stock = SSD.compute_loss(model, [self.target], *args)
        for key, value in model.compute_loss([self.target], *args).items():
            torch.testing.assert_close(value, stock[key], rtol=0, atol=0)
        ignored = model.compute_loss([dict(self.target, ignore_boxes=self.region)], *args)
        gradient, = torch.autograd.grad(ignored["classification"], logits)
        self.assertTrue(torch.all(gradient[0, 1] == 0))
        self.assertTrue(torch.all(gradient[0, [0, 2, 3, 4]].abs().sum(1) > 0))
        torch.testing.assert_close(ignored["bbox_regression"], stock["bbox_regression"])
        all_region = torch.tensor([[0., 0., 40., 40.]])
        positive_only = model.compute_loss([dict(self.target, ignore_boxes=all_region)], *args)
        gradient, = torch.autograd.grad(positive_only["classification"], logits)
        self.assertTrue(torch.all(gradient[0, 1:] == 0))
        empty = dict(boxes=self.anchors[:0], labels=torch.empty(0, dtype=torch.long), ignore_boxes=all_region)
        losses = model.compute_loss([empty], outputs, [self.anchors], [torch.full((5,), -1)])
        self.assertEqual([v.item() for v in losses.values()], [0., 0.])

    def test_fcos_stock_and_filtered_gradients(self):
        name = "fcos_resnet50_fpn"
        head = make_model(name, load_config(name), pretrained=False).head
        outputs = {key: torch.rand(1, 5, size, requires_grad=True) for key, size in
                   (("cls_logits", 5), ("bbox_regression", 4), ("bbox_ctrness", 1))}
        args = (outputs, [self.anchors], [self.match])
        stock = FCOSHead.compute_loss(head, [self.target], *args)
        for key, value in head.compute_loss([self.target], *args).items():
            torch.testing.assert_close(value, stock[key], rtol=0, atol=0)
        losses = head.compute_loss([dict(self.target, ignore_boxes=self.region)], *args)
        gradient, = torch.autograd.grad(losses["classification"], outputs["cls_logits"])
        self.assertTrue(torch.all(gradient[0, 1] == 0))
        self.assertTrue(torch.all(gradient[0, [0, 2, 3, 4]].abs().sum(1) > 0))
        for key in ("bbox_regression", "bbox_ctrness"):
            torch.testing.assert_close(losses[key], stock[key], rtol=0, atol=0)
        empty = dict(boxes=self.anchors[:0], labels=torch.empty(0, dtype=torch.long),
                     ignore_boxes=torch.tensor([[0., 0., 40., 40.]]))
        losses = head.compute_loss([empty], outputs, [self.anchors], [torch.full((5,), -1)])
        self.assertEqual([v.item() for v in losses.values()], [0., 0., 0.])

    def test_faster_background_assignment_and_empty_samples(self):
        name = "fasterrcnn_resnet50_fpn"
        model = make_model(name, load_config(name), pretrained=False)
        anchors = [self.anchors]
        labels, _ = RegionProposalNetwork.assign_targets_to_anchors(model.rpn, anchors, [self.target])
        plain, _ = model.rpn.assign_targets_to_anchors(anchors, [self.target])
        torch.testing.assert_close(labels[0], plain[0])
        objectness = torch.rand(5, requires_grad=True)
        predicted_deltas = torch.ones(5, 4, requires_grad=True)
        regression_targets = torch.zeros_like(predicted_deltas)
        stock = RegionProposalNetwork.compute_loss(model.rpn, objectness, predicted_deltas, plain, [regression_targets])
        baseline = model.rpn.compute_loss(objectness, predicted_deltas, plain, [regression_targets])
        torch.testing.assert_close(baseline, stock, rtol=0, atol=0)
        target = dict(self.target, ignore_boxes=self.region)
        masked, _ = model.rpn.assign_targets_to_anchors(anchors, [target])
        self.assertEqual(masked[0].tolist(), [1., -1., 0., 0., 0.])
        cls, regression = model.rpn.compute_loss(objectness, predicted_deltas, masked, [regression_targets])
        torch.testing.assert_close(regression, stock[1], rtol=0, atol=1e-7)
        gradient, = torch.autograd.grad(cls, objectness)
        stock_gradient, = torch.autograd.grad(stock[0], objectness)
        self.assertEqual(gradient[1].item(), 0)
        torch.testing.assert_close(gradient[[0, 2, 3, 4]], stock_gradient[[0, 2, 3, 4]])
        proposals, _, roi_labels, _ = model.roi_heads.select_training_samples(anchors, [target])
        self.assertFalse((proposals[0] == self.anchors[1]).all(1).any())
        self.assertEqual(roi_labels[0].tolist().count(1), 2)  # Original positive and GT proposal.
        self.assertEqual(model.roi_heads._stock_count.item(), len(roi_labels[0]) + 1)
        torch.manual_seed(11)
        plain = model.roi_heads.select_training_samples(anchors, [self.target])
        from torchvision.models.detection.roi_heads import RoIHeads
        torch.manual_seed(11)
        stock = RoIHeads.select_training_samples(model.roi_heads, anchors, [self.target])
        for left, right in zip(plain, stock):
            torch.testing.assert_close(left, right)

        empty = dict(boxes=self.anchors[:0], labels=torch.empty(0, dtype=torch.long),
                     ignore_boxes=torch.tensor([[0., 0., 40., 40.]]))
        labels, regression_targets = model.rpn.assign_targets_to_anchors(anchors, [empty])
        rpn_losses = model.rpn.compute_loss(torch.rand(5), torch.rand(5, 4), labels, regression_targets)
        self.assertEqual([v.item() for v in rpn_losses], [0., 0.])
        features = {"0": torch.zeros(1, 256, 8, 8)}
        _, roi_losses = model.roi_heads(features, anchors, [(40, 40)], [empty])
        self.assertEqual([v.item() for v in roi_losses.values()], [0., 0.])

    def test_patch_policy(self):
        gt = np.array([[2., 2., 5., 5.]])
        ignore = np.array([[6., 6., 10., 10.]])
        empty = np.empty((0, 4))
        windows = np.array([[0, 0, 3, 3], [5, 5, 7, 7], [0, 0, 2, 2], [6, 6, 9, 9]])
        self.assertEqual(patch_labels(windows, gt, ignore, empty).tolist(),
                         ["ambiguous", "ignore", "negative", "ignore"])
        self.assertEqual(patch_labels(windows, gt, ignore, empty, complete_geometry=False).tolist(),
                         ["ambiguous", "ignore", "ambiguous", "ignore"])
        row = dict(width=64, height=64, numeric_image_id=17, annotation_status="partial_gt")
        annotations = dict(positive_annotations=[dict(class_id=2, bbox_xyxy=[6.5, 6.5, 8.5, 8.5])],
                           ignore_regions=[dict(bbox_xyxy=ignore[0])],
                           invalid_annotations=[dict(source_role="target")], other_annotations=[])
        actual = image_patches(row, annotations, 42)
        np.testing.assert_array_equal(actual, [[6, 6, 9, 9, 2]])
        np.testing.assert_array_equal(actual, image_patches(row, annotations, 42))

    def test_resume_matches_uninterrupted_optimizer_schedule_and_rng(self):
        config = dict(seed=42, epochs=2, batch_size=2, accumulation=2, learning_rate=0.01, weight_decay=0.0,
                      momentum=.9, warmup_updates=2, lr_min_factor=.01, checkpoint_every_updates=2,
                      log_every_updates=2, horizontal_flip=.5, workers=0, metric_reserve_seconds=0)
        dataset = TensorDataset(torch.arange(9 * 3 * 4 * 4).reshape(9, 3, 4, 4).float() / 432,
                                torch.arange(9) % 6)
        order = list(EpochOrder(dataset, 42, 0, 0))
        self.assertEqual(sorted(order), list(range(9)))
        stock = torch.utils.data.DataLoader(range(9), shuffle=True, batch_size=None,
                                            generator=torch.Generator().manual_seed(43))
        self.assertEqual(order, list(stock))
        self.assertEqual(list(EpochOrder(dataset, 42, 0, 4)), order[4:])
        actual_datasets = (dataset, {}, {})
        metrics = dict(bdd100k=dict(mAP50_95=.25), visdrone2019=dict(mAP50_95=.5))

        def validation(model, name, val, config, device, stage, expired, **kwargs):
            stage.mkdir(parents=True, exist_ok=True)
            return metrics

        with tempfile.TemporaryDirectory() as base, patch("kaggle_baselines.train.datasets", return_value=actual_datasets), \
             patch("kaggle_baselines.train.make_model", side_effect=lambda *a, **k: nn.Sequential(
                 nn.Flatten(), nn.Dropout(.1), nn.Linear(48, 6))), \
             patch("kaggle_baselines.train.validate", side_effect=validation):
            baseline, first, second = (Path(base) / name for name in ("baseline", "first", "second"))
            args = (NAME, config, None, None)
            kwargs = dict(precision="fp32", device=CPU, pretrained=False, session_minutes=None)
            run(*args, baseline, **kwargs)
            paused = run(*args, first, session_updates=4, **kwargs)
            self.assertEqual([paused[key] for key in ("epoch", "cursor", "updates")], [1, 4, 4])
            run(*args, second, resume=newest_checkpoint(first), **kwargs)
            goal, resumed = [load(newest_checkpoint(folder)) for folder in (baseline, second)]
            for key in ("model", "optimizer", "scheduler", "rng"):
                if key == "rng":
                    torch.testing.assert_close(goal[key]["torch"], resumed[key]["torch"], rtol=0, atol=0)
                else:
                    torch.testing.assert_close(goal[key], resumed[key], rtol=0, atol=0)
            for left, right in zip(goal["progress"]["history"], resumed["progress"]["history"], strict=True):
                self.assertEqual({k: v for k, v in left.items() if k != "train_seconds"},
                                 {k: v for k, v in right.items() if k != "train_seconds"})
            self.assertTrue((second / "best.pt").is_file())
            self.assertTrue((second / "metrics.csv").is_file())
            self.assertTrue((second / "events.jsonl").is_file())

    def test_resumable_validation(self):
        # Real P05 records from a tiny reader slice with fixed predictions.
        name = "fcos_resnet50_fpn"
        dataset = reader("visdrone2019", "val", name, OUTPUT, ImageRoots.local())
        samples = [dataset[i] for i in range(3)]

        class EmptyModel(nn.Module):
            def forward(self, images):
                return [dict(boxes=torch.zeros(0, 4), scores=torch.zeros(0),
                             labels=torch.zeros(0, dtype=torch.long)) for _ in images]

        model = EmptyModel()
        with tempfile.TemporaryDirectory() as base:
            stage = Path(base) / "pending"
            checks = iter([False, True, True])
            partial = validate(model, name, {"visdrone2019": samples}, {"workers": 0}, CPU,
                               stage, lambda *__: next(checks))
            self.assertIsNone(partial)
            self.assertTrue((stage / "visdrone2019/000000-000001.pt").is_file())
            result = validate(model, name, {"visdrone2019": samples}, {"workers": 0}, CPU,
                              stage, lambda *__: False)
            self.assertEqual(result["visdrone2019"]["images"], 3)
            self.assertIsNotNone(validate_item(model, name, samples[0], {}, CPU)[0])


if __name__ == "__main__":
    unittest.main()
