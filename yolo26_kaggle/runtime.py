"""YOLO26x training on the locked P04 splits with IG03 background masking."""

import argparse
from collections import defaultdict
from copy import copy, deepcopy
import json
import math
import os
from pathlib import Path
import pickle
import time

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler
from ultralytics import __version__
from ultralytics.data.augment import Compose, Format, LetterBox, RandomFlip
from ultralytics.data.build import seed_worker
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import LOGGER, RANK
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss
from ultralytics.utils.torch_utils import unwrap_model

from p05.evaluation import evaluate, image_record


VERSION = "8.4.26"
SIZE = 1536
SHARDS = 16
BATCH = 2
SEED = 42
STATS = ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")


def read_records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


class P04Dataset(YOLODataset):
    def get_labels(self):
        split = "train" if self.augment else "val"
        root = Path(self.data["image_root"])
        selected = set(self.im_files)
        self.original = {}
        labels = {}
        for name, height, width, gt, ignore in read_records(Path(self.data["p04_records"]) / f"{split}.jsonl"):
            image = str(root / name)
            if image not in selected:
                continue
            if not self.augment:
                self.original[image] = (name, gt, ignore)
            positive = np.asarray(gt, dtype=np.float32).reshape(-1, 5)
            regions = np.asarray(ignore, dtype=np.float32).reshape(-1, 4) if self.augment else positive[:0, :4]
            # Carry ignore through the same geometry as GT using an internal sentinel.
            # It is removed before collation and never reaches task-aligned assignment.
            boxes = np.concatenate((positive[:, :4], regions)) / np.array([width, height] * 2, np.float32)
            classes = np.concatenate((positive[:, 4], np.full(len(regions), -1, np.float32)))
            labels[image] = dict(im_file=image, shape=(height, width), cls=classes[:, None],
                                 bboxes=boxes, segments=[], normalized=True, bbox_format="xyxy")
        return [labels[image] for image in self.im_files]

    def build_transforms(self, hyp=None):
        transforms = [LetterBox(new_shape=(self.imgsz, self.imgsz), scaleup=self.augment)]
        if self.augment:
            transforms.append(RandomFlip(p=hyp.fliplr, direction="horizontal"))
        return Compose([*transforms, Format(bbox_format="xywh", normalize=True, batch_idx=True)])

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        ignored = sample["cls"].view(-1) < 0
        sample["ignore_boxes"] = sample["bboxes"][ignored]
        for key in ("cls", "bboxes", "batch_idx"):
            sample[key] = sample[key][~ignored]
        return sample


def background_mask(points, foreground, boxes, shape):
    """Return task-aligned background whose center lies in a half-open ignore region."""
    height, width = shape
    result = torch.zeros_like(foreground)
    points = points.float()
    for selected, xywh in zip(result, boxes, strict=True):
        if not xywh.numel():
            continue
        xywh = xywh.to(device=points.device, dtype=torch.float32)
        center, half_size = (xywh * points.new_tensor([width, height, width, height])).split(2, dim=1)
        half_size = half_size / 2
        left, right = center - half_size, center + half_size
        for low, high in zip(left.split(16), right.split(16), strict=True):
            selected |= ((points[:, None] >= low) & (points[:, None] < high)).all(-1).any(-1)
    return result & ~foreground


class IgnoreLoss(v8DetectionLoss):
    def __init__(self, model, tal_topk=10, tal_topk2=None):
        super().__init__(model, tal_topk, tal_topk2)
        self.stock_bce = self.bce
        self.bce = self.masked_bce
        self.regions = None
        self.mask = None
        self.assigner.register_forward_hook(self.capture_background)

    def capture_background(self, module, inputs, output):
        if self.regions is not None:
            self.mask = background_mask(inputs[2], output[3], self.regions, self.image_shape)

    def masked_bce(self, scores, targets):
        if self.mask is None:
            return self.stock_bce(scores, targets)
        # Zero both the ignored BCE contribution and its gradient.
        mask = self.mask.unsqueeze(-1)
        return self.stock_bce(scores.masked_fill(mask, 0), targets).masked_fill(mask, 0)

    def get_assigned_targets_and_loss(self, preds, batch):
        regions = batch.get("ignore_boxes", ())
        if any(region.numel() for region in regions):
            self.regions = regions
            self.image_shape = batch["img"].shape[-2:]
        try:
            return super().get_assigned_targets_and_loss(preds, batch)
        finally:
            self.regions = self.mask = None


def criterion(model):
    if not model.end2end:
        raise ValueError("Expected the YOLO26 end-to-end detection head")
    return E2ELoss(model, loss_fn=IgnoreLoss)


class ShardSampler(Sampler):
    """Cover a shuffled full split each pass, with balanced DDP optimizer groups."""

    def __init__(self, size, rank, shards, effective_batch):
        self.size = size
        self.rank = rank
        self.shards = shards
        self.segment = math.ceil(size / (shards * effective_batch)) * effective_batch
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.segment // BATCH

    def __iter__(self):
        pass_index, segment_index = divmod(self.epoch, self.shards)
        rng = np.random.default_rng(SEED + pass_index)
        order = rng.permutation(self.size)
        order = np.resize(order, self.shards * self.segment)
        start = segment_index * self.segment
        return iter(order[start + self.rank:start + self.segment:BATCH].tolist())


class P04Validator(DetectionValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        self.records = {}

    def update_metrics(self, preds, batch):
        for index, pred in enumerate(preds):
            image = batch["im_file"][index]
            name, gt, ignore = self.dataloader.dataset.original[image]
            ratio, pad = batch["ratio_pad"][index]
            height, width = batch["ori_shape"][index]
            boxes = pred["bboxes"].float().cpu().numpy()
            boxes -= np.asarray([pad[0], pad[1]] * 2)
            # Undo the two resize steps with the actual x/y scales from the loader.
            boxes /= np.asarray([ratio[1], ratio[0]] * 2)
            boxes = boxes.clip(0, [width, height, width, height])
            target = np.asarray(gt, dtype=np.float64).reshape(-1, 5)
            self.records[name] = image_record(
                dict(boxes=boxes, scores=pred["conf"].float().cpu().numpy(), labels=pred["cls"].cpu().numpy()),
                target[:, :4], target[:, 4], ignore, self.args.max_det)

    def gather_stats(self):
        folder = Path(os.environ["YOLO26_DATA_ROOT"])
        path = folder / f"validation-rank-{RANK}.pkl"
        with path.open("wb") as stream:
            pickle.dump(self.records, stream, protocol=5)
        dist.barrier()
        if RANK == 0:
            with (folder / "validation-rank-1.pkl").open("rb") as stream:
                peer = pickle.load(stream)
            if self.records.keys() & peer.keys():
                raise RuntimeError("Validation ranks overlap")
            self.records.update(peer)
            if len(self.records) != len(self.dataloader.dataset):
                raise RuntimeError("Validation did not cover the full split")

    def get_stats(self):
        groups = defaultdict(dict)
        for name, record in self.records.items():
            groups[name.split("/")[1]][name] = record
        domains = {source: evaluate(records, 0.25, report_ignore_subsets=source == "visdrone2019")
                   for source, records in sorted(groups.items())}
        average = {metric: float(np.mean([result["all"][metric] for result in domains.values()]))
                   for metric in ("precision", "recall", "mAP50", "mAP50_95")}
        self.report = dict(mean_across_domains=average, domains=domains)
        return dict(zip(STATS, average.values()), fitness=average["mAP50_95"])

    def print_results(self):
        LOGGER.info(json.dumps(self.report["mean_across_domains"]))


def atomic_save(payload, destination):
    temporary = destination.with_suffix(".partial")
    torch.save(payload, temporary)
    temporary.replace(destination)


class P04Trainer(DetectionTrainer):
    def __init__(self, overrides, *, smoke, deadline):
        self.smoke = smoke
        self.deadline = deadline
        self.shards = 1 if smoke else SHARDS
        self.successful_smoke_steps = 0
        self.validation_report = None
        self.validated = False
        self.max_shard_seconds = 0.0
        super().__init__(overrides=overrides)
        self.add_callback("on_train_end", lambda trainer: LOGGER.info(f"Saved checkpoint to {trainer.last}"))
        self.add_callback("on_fit_epoch_end", self.stop_at_boundary)

    def build_dataset(self, img_path, mode="train", batch=None):
        training = mode == "train"
        return P04Dataset(img_path=img_path, batch_size=batch, imgsz=self.args.imgsz, augment=training,
                          hyp=self.args, rect=not training, cache=False, stride=32, pad=0.0,
                          data=self.data, task="detect")

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if mode == "val":
            return super().get_dataloader(dataset_path, batch_size=1, rank=rank, mode=mode)
        dataset = self.build_dataset(dataset_path, mode, batch_size)
        return DataLoader(
            dataset, batch_size=batch_size, sampler=ShardSampler(len(dataset), rank, self.shards, BATCH),
            num_workers=self.args.workers, persistent_workers=bool(self.args.workers),
            worker_init_fn=seed_worker, pin_memory=True, collate_fn=dataset.collate_fn,
            generator=torch.Generator().manual_seed(SEED + rank),
        )

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return P04Validator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)

    def validate(self):
        self.validated = self.smoke or (self.epoch + 1) % self.shards == 0
        if not self.validated:
            return self.metrics, self.best_fitness or 0.0
        metrics, fitness = super().validate()
        if RANK == 0:
            self.validation_report = dict(pass_number=(self.epoch + 1) // self.shards, **self.validator.report)
        return metrics, fitness

    def optimizer_step(self):
        if not self.amp:
            raise RuntimeError("AMP is required for the 1536/T4 experiment")
        if self.smoke:
            if not self.loss.isfinite():
                raise FloatingPointError("Non-finite smoke loss")
            previous_scale = self.scaler.get_scale()
        super().optimizer_step()
        if self.smoke and self.scaler.get_scale() >= previous_scale:
            self.successful_smoke_steps += 1

    def stop_at_boundary(self, trainer):
        if RANK != 0 or self.smoke:
            return
        if not self.validated:
            self.max_shard_seconds = max(self.max_shard_seconds, self.epoch_time)
        validation_reserve = 3600 if (self.epoch + 2) % self.shards == 0 else 0
        if time.time() + max(300, 1.25 * self.max_shard_seconds) + validation_reserve >= self.deadline:
            self.stop = True
            LOGGER.info("Session budget reached at a saved shard boundary")

    def _load_checkpoint_state(self, ckpt):
        super()._load_checkpoint_state(ckpt)
        if "p04_live_state" not in ckpt:
            raise ValueError("Expected a resumable P04 checkpoint")
        unwrap_model(self.model).load_state_dict(ckpt["p04_live_state"])
        loss = unwrap_model(self.model).init_criterion()
        loss.updates = ckpt["epoch"]
        loss.update()
        unwrap_model(self.model).criterion = loss
        self.validation_report = ckpt.get("p04_validation")
        self.max_shard_seconds = ckpt.get("p04_max_shard_seconds", 0.0)
        if RANK == 0:
            self.csv.write_text(ckpt["p04_results_csv"], encoding="utf-8")

    def resume_training(self, ckpt):
        if self.resume:
            if ckpt.get("p04_fingerprint") != os.environ["YOLO26_FINGERPRINT"]:
                raise ValueError("The checkpoint belongs to a different P04 label export")
            if ckpt["epoch"] + 1 >= self.epochs:
                raise TrainingComplete
        super().resume_training(ckpt)

    def save_model(self):
        averaged = copy(self.ema.ema)
        averaged.__dict__.pop("criterion", None)
        # Training uses FP32 master weights. Keep both those weights and the FP32 EMA.
        inference = dict(model=None, ema=deepcopy(averaged).cpu(), train_args=vars(self.args).copy(),
                         version=VERSION, p04_validation=self.validation_report)
        if self.validated and self.fitness == self.best_fitness:
            atomic_save(inference, self.best)
        last = dict(inference, epoch=self.epoch, optimizer=self.optimizer.state_dict(),
                    scaler=self.scaler.state_dict(), updates=self.ema.updates, best_fitness=self.best_fitness,
                    p04_live_state=unwrap_model(self.model).state_dict(),
                    p04_fingerprint=os.environ["YOLO26_FINGERPRINT"],
                    p04_results_csv=self.csv.read_text(encoding="utf-8"),
                    p04_max_shard_seconds=self.max_shard_seconds)
        atomic_save(last, self.last)
        if self.validation_report:
            path = self.save_dir / "validation_p04.json"
            path.write_text(json.dumps(self.validation_report, indent=2) + "\n", encoding="utf-8")

    def final_eval(self):
        # The final scheduled validation already ran. Keep optimizer state in last.pt.
        if self.smoke:
            if not self.successful_smoke_steps:
                raise FloatingPointError("Smoke completed without an optimizer step")
            LOGGER.info(f"1536 smoke complete; rank {RANK} peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


class TrainingComplete(Exception):
    """A valid checkpoint already reached the session's planned number of passes."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--passes", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if __version__ != VERSION or int(os.environ.get("WORLD_SIZE", 0)) != BATCH:
        raise RuntimeError(f"Use Ultralytics {VERSION} and start this module with torchrun on two GPUs")
    cv2.setNumThreads(0)
    DetectionModel.init_criterion = criterion
    total = 1 if args.smoke else args.passes * SHARDS
    options = dict(
        model=args.weights, data=args.data, resume=args.weights if args.resume else False,
        project=str(args.output.parent), name=args.output.name, exist_ok=True, epochs=total,
        imgsz=SIZE, device="0,1", batch=BATCH, nbs=BATCH,
        amp=True, workers=1, optimizer="SGD", lr0=0.0005, lrf=0.01, momentum=0.9,
        weight_decay=0.0001, warmup_epochs=0.0, cos_lr=True, seed=SEED,
        max_det=500, conf=0.001, fliplr=0.5, mosaic=0.0, close_mosaic=0, multi_scale=0.0,
        plots=False, val=True, patience=0, cache=False, save=True, save_period=-1,
    )
    trainer = P04Trainer(options, smoke=args.smoke, deadline=args.deadline)
    if trainer.args.epochs != total or trainer.args.imgsz != SIZE or trainer.args.batch != BATCH:
        raise ValueError("The checkpoint plan differs from this notebook configuration")
    try:
        trainer.train()
    except TrainingComplete:
        LOGGER.info("This checkpoint already completed the configured passes")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
