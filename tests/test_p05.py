import importlib.util
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torchvision.models.detection.retinanet import RetinaNetHead
from torchvision.models.detection._utils import Matcher
from torchvision.models.detection.transform import GeneralizedRCNNTransform, resize_boxes
from torchvision.ops import box_iou

from detection_data.sources import sha256
from p05.evaluation import AREA_RANGES, evaluate, image_record, match_image, union_ioa
from p05.model import ExperimentHead, IgnoreTransform, background_inside, cpu_match, protected_pixels
from p05.pipeline import (amp_setup, data_loader, load_checkpoint, optimizer_and_schedule,
                          prepared_batch, read_config, remaining_loader, save_checkpoint, train_epoch)


@pytest.mark.parametrize("ignore,gt", [
    ([], [[2, 2, 4, 4]]),
    ([[0, 0, 2, 2]], [[3, 3, 5, 5]]),
    ([[0, 0, 4, 4]], [[2, 2, 5, 5]]),
    ([[0, 0, 6, 6]], [[2, 2, 4, 4]]),
    ([[0, 0, 4, 4], [2, 2, 6, 6]], [[1, 1, 4, 4], [2, 2, 5, 5]]),
    ([[2, 2, 5, 2], [3.1, 2.4, 5.9, 5.1]], [[4.8, 3.2, 5.2, 5.9]]),
    ([[1, 1, 4, 5]], []),
])
def test_protected_mask(ignore, gt):
    image = torch.ones(3, 6, 6)
    masked, actual = protected_pixels(image, torch.tensor(ignore).reshape(-1, 4), torch.tensor(gt).reshape(-1, 4))
    expected = torch.zeros(6, 6, dtype=torch.bool)
    for y in range(6):
        for x in range(6):
            inside = any(l <= x < x + 1 <= r and t <= y < y + 1 <= b for l, t, r, b in ignore)
            protected = any(l < x + 1 and r > x and t < y + 1 and b > y for l, t, r, b in gt)
            expected[y, x] = inside and not protected
    assert torch.equal(actual, expected)
    assert torch.equal((masked != image).any(0), expected)
    assert torch.equal(image, torch.ones_like(image))


def test_resize_flip_gt_and_validation():
    base = GeneralizedRCNNTransform(13, 23, [0] * 3, [1] * 3)
    image = torch.ones(3, 8, 11)
    meta = {"annotations": {"ignore_regions": [{"bbox_xyxy": [1, 1, 8, 6]}],
                            "other_annotations": [{"source_class_id": 11, "bbox_xyxy": [0, 0, 11, 8]}]}}
    batch = ([image], [{"boxes": torch.tensor([[2., 2., 4., 4.]]), "labels": torch.tensor([0])}], [meta])
    flipped, targets = prepared_batch(batch, torch.device("cpu"), flip_probability=1, training=True)
    assert targets[0]["ignore_boxes"].tolist() == [[3, 1, 10, 6]]
    assert targets[0]["boxes"].tolist() == [[7, 2, 9, 4]]
    orig, orig_targets = base(flipped, targets)
    variants = {name: IgnoreTransform(base, name) for name in ("IG02", "IG03")}
    masked, masked_targets = variants["IG02"](flipped, targets)
    assert torch.equal(masked_targets[0]["boxes"], orig_targets[0]["boxes"])
    assert torch.equal(masked_targets[0]["labels"], targets[0]["labels"])
    h, w = orig.image_sizes[0]
    gt = orig_targets[0]["boxes"][0]
    x1, y1 = gt.floor().int()[:2]
    x2, y2 = gt.ceil().int()[2:]
    assert torch.equal(orig.tensors[..., y1:y2, x1:x2], masked.tensors[..., y1:y2, x1:x2])
    assert not torch.equal(orig.tensors, masked.tensors)
    loss_images, loss_targets = variants["IG03"](flipped, targets)
    assert torch.equal(loss_images.tensors, orig.tensors)
    torch.testing.assert_close(loss_targets[0]["ignore_boxes"], resize_boxes(targets[0]["ignore_boxes"], (8, 11), (h, w)))
    for transform in variants.values():
        transform.eval()
        output, _ = transform(flipped)
        reference, _ = base.eval()(flipped)
        assert torch.equal(output.tensors, reference.tensors)


def test_ignore_loss_gradients_and_stock_equivalence():
    stock = RetinaNetHead(8, 1, 5)
    adapter = ExperimentHead(stock, "IG03")
    anchors = [torch.tensor([[0., 0., 4., 4.], [10., 0., 14., 4.], [2., 0., 6., 4.],
                             [6., 0., 10., 4.], [0., 0., 4., 4.]])]
    matches = [torch.tensor([0, 1, -1, -1, -2])]
    target = {"boxes": torch.tensor([[0., 0., 4., 4.], [10., 0., 14., 4.]]), "labels": torch.tensor([0, 4]),
              "ignore_boxes": torch.tensor([[0., 0., 8., 5.], [5., 5., 10., 5.]])}
    assert background_inside(anchors[0], matches[0], target["ignore_boxes"]).tolist() == [False, False, True, False, False]
    logits = torch.zeros(1, 5, 5, requires_grad=True)
    regression = torch.full((1, 5, 4), 0.1, requires_grad=True)
    outputs = {"cls_logits": logits, "bbox_regression": regression}
    actual = adapter.compute_loss([target], outputs, anchors, matches)
    ref = stock.compute_loss([target], outputs, anchors, matches)
    actual_grad = torch.autograd.grad(actual["classification"], logits, retain_graph=True)[0]
    ref_grad = torch.autograd.grad(ref["classification"], logits, retain_graph=True)[0]
    assert actual_grad[0, 2].count_nonzero() == 0
    assert ref_grad[0, 2].count_nonzero() == 5
    torch.testing.assert_close(actual_grad[:, [0, 1, 3, 4]], ref_grad[:, [0, 1, 3, 4]], atol=0, rtol=0)
    assert actual_grad[0, 0, 0] < 0
    torch.testing.assert_close(actual["bbox_regression"], ref["bbox_regression"], atol=0, rtol=0)
    empty = dict(target, ignore_boxes=torch.empty(0, 4))
    same = adapter.compute_loss([empty], outputs, anchors, matches)
    torch.testing.assert_close(same, ref, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(same["classification"], logits)[0], ref_grad, atol=0, rtol=0)


@pytest.mark.parametrize("ignore", [[], [[0, 0, 20, 20]]])
def test_ignore_loss_empty_ground_truth(ignore):
    adapter = ExperimentHead(RetinaNetHead(8, 1, 5), "IG03")
    logits = torch.zeros(1, 2, 5, requires_grad=True)
    regression = torch.ones(1, 2, 4, requires_grad=True)
    target = {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long),
              "ignore_boxes": torch.tensor(ignore, dtype=torch.float32).reshape(-1, 4)}
    loss = adapter.compute_loss([target], {"cls_logits": logits, "bbox_regression": regression},
                                [torch.tensor([[0., 0., 4., 4.], [5., 5., 9., 9.]])], [torch.tensor([-1, -1])])
    total = sum(loss.values())
    assert torch.isfinite(total)
    total.backward()
    assert bool(logits.grad.count_nonzero()) == (not bool(ignore))
    assert not bool(regression.grad.count_nonzero())


def test_cpu_matching_preserves_stock_thresholds_and_low_quality_ties():
    gt = torch.tensor([[0., 0., 5., 5.], [10., 10., 20., 20.]])
    anchors = torch.tensor([[0., 0., 4., 4.], [0., 0., 2., 5.], [10., 10., 15., 15.],
                            [15., 15., 20., 20.], [70., 22., 80., 32.]])
    matcher = Matcher(.5, .4, allow_low_quality_matches=True)
    baseline = matcher(box_iou(gt, anchors))
    assert baseline.tolist() == [0, -2, 1, 1, -1]
    assert torch.equal(cpu_match(matcher, gt, anchors), baseline)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA cross-device matcher parity")
def test_matching_offload_agrees_with_native_cuda_for_bf16_anchors():
    generator = torch.Generator().manual_seed(42)
    starts = torch.randint(0, 300, (4096, 2), generator=generator).float()
    sizes = torch.randint(4, 80, (4096, 2), generator=generator).float()
    anchors = torch.cat((starts, starts + sizes), dim=1).to("cuda", dtype=torch.bfloat16)
    gt = torch.cat((starts[:32] + 1, starts[:32] + sizes[:32] + 1), dim=1).cuda()
    matcher = Matcher(.5, .4, allow_low_quality_matches=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        native = matcher(box_iou(gt, anchors))
        offloaded = cpu_match(matcher, gt, anchors)
    assert torch.equal(offloaded, native)


def test_recovery_checkpoint_replays_remaining_batches(tmp_path):
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.5))
            self.head = SimpleNamespace(anchor_counts=torch.zeros(4))
            self.transform = SimpleNamespace(pixel_counts=[])
            self.match_offload_images = 0

        def forward(self, images, targets):
            error = (self.weight * images[0][0, 0, 0] - targets[0]["boxes"][0, 0]).square()
            return {"classification": error, "bbox_regression": error * .25}

    records = [(torch.tensor([[[float(index), 0.]]]), {"boxes": torch.tensor([[0., 0., 1., 1.]])},
                {"annotations": {"ignore_regions": []}, "image": {"image_id": str(index)}})
               for index in range(1, 11)]
    config = dict(read_config(), workers=0, amp="off", minimum_free_c_gib=0, minimum_free_d_gib=0,
                  checkpoint_every_updates=2, log_every_updates=1)
    device = torch.device("cpu")
    events = []
    log = SimpleNamespace(log=lambda event, **keys: events.append((event, keys)))
    checkpoint = tmp_path / "recovery.pt"

    def setup():
        model = Toy()
        optimizer, schedule = optimizer_and_schedule(model, config, 3)
        return model, optimizer, schedule, amp_setup(config, device)

    baseline, optimizer, schedule, amp = setup()
    random.seed(43)
    _, expected = train_epoch(baseline, data_loader(records, config, 43, device, shuffle=True),
                              optimizer, schedule, config, device, amp, log, 1, 0)

    split, optimizer, schedule, amp = setup()
    random.seed(43)

    def checkpoint_update(updates, cursor):
        save_checkpoint(checkpoint, split, optimizer, schedule, amp[2], {"test": 1}, 0, updates, -1, cursor=cursor)

    train_epoch(split, data_loader(records, config, 43, device, shuffle=True), optimizer, schedule, config, device,
                amp, log, 1, 0, on_update=checkpoint_update, stop_after=2)
    resumed, optimizer, schedule, amp = setup()
    _, updates, _, cursor = load_checkpoint(checkpoint, resumed, optimizer, schedule, amp[2], {"test": 1},
                                             include_cursor=True)
    loader = remaining_loader(data_loader(records, config, 43, device, shuffle=True), cursor["next_batch"])
    assert (updates, cursor["next_batch"], len(loader)) == (2, 8, 2)
    updates, result = train_epoch(resumed, loader, optimizer, schedule, config, device, amp, log, 1, updates,
                                  cursor=cursor)
    assert updates == 3
    assert result["total_loss"] == expected["total_loss"]
    torch.testing.assert_close(resumed.weight, baseline.weight, rtol=0, atol=0)


def detection(boxes, labels, scores):
    return dict(boxes=boxes, labels=labels, scores=scores)


def test_evaluator_ignore_and_errors():
    gt = [[0, 0, 10, 10], [30, 0, 40, 10]]
    extra = [[13, 0, 23, 10], [45, 0, 55, 10], [60, 0, 70, 10]]
    regions = [[0, 0, 18, 10], [16, 0, 19, 10], [45, 0, 49, 10]]
    pred = detection([gt[0], gt[0], gt[0], *extra], [0, 0, 1, 0, 0, 0], [.99, .98, .97, .96, .95, .94])
    record = image_record(pred, gt, [0, 1], regions, 500)
    assert union_ioa(np.asarray(extra[0]), np.asarray(regions)) == pytest.approx(.6)
    assert union_ioa(np.array([10, 0, 20, 10]), np.array([[10, 0, 13, 10], [12, 0, 15, 10]])) == .5
    _, class0, _ = match_image(record["classes"][0], .5, AREA_RANGES[0])
    _, class1, _ = match_image(record["classes"][1], .5, AREA_RANGES[0])
    assert class0.tolist() == [1, 0, -1, 0, 0]
    assert class1.tolist() == [0]
    none = image_record(detection([], [], []), [[70, 0, 80, 10]], [2], [], 500)
    false_alarm = image_record(detection([[5, 5, 9, 9]], [3], [.9]), [], [], [], 500)
    report = evaluate({1: record, 2: none, 3: false_alarm}, .25)
    assert report["all"]["TP"] == 1
    assert report["all"]["FP"] == 5
    assert report["all"]["FN"] == 2
    assert report["all"]["precision"] == pytest.approx(1 / 6)
    assert report["all"]["recall"] == pytest.approx(1 / 3)
    assert report["with_ignore"]["images"] == 1
    assert report["without_ignore"]["images"] == 2


def test_dense_and_detection_limit():
    gt = [[i * 10., 0, i * 10. + 8., 8.] for i in range(320)]
    prediction = detection(gt, [0] * len(gt), [.7] * len(gt))
    dense = image_record(prediction, gt, [0] * len(gt), [], 500)
    assert evaluate({1: dense}, .25)["all"]["mAP50_95"] == 1
    limited = image_record(prediction, gt, [0] * len(gt), [], 300)
    assert evaluate({1: limited}, .25)["all"]["recall"] == 300 / 320


def test_coco_bbox_parity():
    path = Path(read_config()["storage"]) / "reference" / "cocoeval.py"
    if not path.is_file():
        pytest.skip("COCOeval reference source is absent")
    assert sha256(path) == "e514af401848d5a4cc5d3512bd93d2c317f92272c6d30f218e0f00b7b4110534"
    spec = importlib.util.spec_from_file_location("p05._reference_coco", path)
    ref = importlib.util.module_from_spec(spec)

    def bbox_iou(dets, gts, crowds):
        assert not any(crowds)
        if not dets or not gts:
            return []
        boxes = [torch.tensor(rows, dtype=torch.float64) for rows in (dets, gts)]
        for box in boxes:
            box[:, 2:] += box[:, :2]
        return box_iou(*boxes).numpy()

    with patch.dict(sys.modules, {"p05.mask": SimpleNamespace(iou=bbox_iou)}):
        spec.loader.exec_module(ref)

    # Older COCOapi references np.float, removed in NumPy 2.
    class ReferenceNumpy:
        float = float

        def __getattr__(self, name):
            return getattr(np, name)

    ref.np = ReferenceNumpy()
    fixtures = [
        ([[0, 0, 10, 10], [20, 20, 70, 70]], [0, 1],
         detection([[11, 0, 15, 10], [0, 0, 10, 10], [20, 20, 61, 64], [20, 20, 70, 70]], [0, 0, 1, 1], [.95, .9, .8, .6])),
        ([[0, 0, 120, 100], [0, 105, 10, 115]], [0, 1],
         detection([[0, 0, 120, 100]], [0], [.9])),
        ([], [], detection([[0, 0, 9, 9]], [0], [.85])),
    ]

    def annotations(predicted):
        result = []
        for image_id, (boxes, labels, predictions) in enumerate(fixtures, 1):
            rows = zip(predictions["boxes"], predictions["labels"], predictions["scores"]) if predicted else zip(boxes, labels, [None] * len(boxes))
            for (x, y, right, bottom), label, score in rows:
                entry = dict(id=len(result) + 1, image_id=image_id, category_id=label, iscrowd=0,
                             bbox=[x, y, right - x, bottom - y], area=(right - x) * (bottom - y))
                if predicted:
                    entry["score"] = score
                result.append(entry)
        return result

    class CocoAnnotations:
        def __init__(self, rows):
            self.rows = {row["id"]: row for row in rows}

        def getImgIds(self):
            return [1, 2, 3]

        def getCatIds(self):
            return [0, 1]

        def getAnnIds(self, imgIds, catIds):
            return [key for key, row in self.rows.items() if row["image_id"] in imgIds and row["category_id"] in catIds]

        def loadAnns(self, keys):
            return [self.rows[key] for key in keys]

    coco = ref.COCOeval(CocoAnnotations(annotations(False)), CocoAnnotations(annotations(True)), "bbox")
    coco.params.maxDets = [500]
    coco.params.areaRng = [[low, np.nextafter(high, -np.inf)] for low, high in AREA_RANGES]
    coco.evaluate()
    coco.accumulate()
    truth = coco.eval["precision"][..., 0]
    ours = evaluate({key: image_record(pred, boxes, labels, [], 500)
                     for key, (boxes, labels, pred) in enumerate(fixtures, 1)}, .25)["all"]
    for index, key in enumerate(("mAP50_95", "AP_small", "AP_medium", "AP_large")):
        valid = truth[..., index]
        assert ours[key] == pytest.approx(valid[valid >= 0].mean(), abs=1e-12)
    for index, key in ((0, "mAP50"), (5, "AP75")):
        valid = truth[index, ..., 0]
        assert ours[key] == pytest.approx(valid[valid >= 0].mean(), abs=1e-12)
