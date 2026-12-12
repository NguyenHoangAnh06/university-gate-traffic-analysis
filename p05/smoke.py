"""Exercise P05 on real VisDrone samples and a synthetic batch without running an epoch."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Subset

from detection_data.dataset import DetectionDataset, annotation_record, detection_collate
from p05.model import initialization_hash, make_model
from p05.pipeline import (EXPERIMENTS, RunLog, amp_setup, data_loader, load_checkpoint,
                          optimizer_and_schedule, prepared_batch, read_config, save_checkpoint,
                          seed_everything, train_epoch, validation, verify_release)
from p05.storage import configure_project_storage


def sample_indices(dataset):
    """Use dense and sparse images, including a heavily covered image."""
    with dataset.annotations.open("rb") as stream:
        sizes = []
        for index, row in enumerate(dataset.rows):
            annotation = annotation_record(stream, row)
            sizes.append((len(annotation["positive_annotations"]), len(annotation["ignore_regions"]), index))
    with_ignore = [row for row in sizes if row[1]]
    without_ignore = [row for row in sizes if not row[1]]
    covered = max(with_ignore, key=lambda row: row[1])
    dense = max(sizes)
    clean = max(without_ignore)
    sparse = min(without_ignore)
    indices = list(dict.fromkeys(row[2] for row in (covered, dense, clean, sparse)))
    return indices, max(sizes)[0]


def preview(model, dataset, indices, root, device):
    transform = model.transform
    for index in indices:
        image, target, metadata = dataset[index]
        if not metadata["annotations"]["ignore_regions"]:
            continue
        images, targets = prepared_batch(detection_collate([(image, target, metadata)]), device)
        model.eval()
        with torch.no_grad():
            original, _ = transform(images)
            model.train()
            masked, _ = transform(images, targets)
        h, w = masked.image_sizes[0]
        source = original.tensors[0, :, :h, :w].cpu()
        dest = masked.tensors[0, :, :h, :w].cpu()
        mean = source.new_tensor(transform.image_mean)[:, None, None]
        std = source.new_tensor(transform.image_std)[:, None, None]
        pair = ((torch.cat((source, dest), dim=-1) * std + mean).clamp(0, 1) * 255).byte()
        name = metadata["image"]["image_id"].split(":")[-1]
        Image.fromarray(pair.permute(1, 2, 0).numpy()).save(root / f"{name}-before-after.jpg", quality=91)
    return sorted(path.name for path in root.glob("*-before-after.jpg"))


def synthetic_batch():
    image = torch.linspace(.1, .9, 3 * 65 * 96).reshape(3, 65, 96)
    target = {"boxes": torch.tensor([[23., 11., 41., 37.]]), "labels": torch.tensor([0])}
    metadata = {"annotations": {"ignore_regions": [{"bbox_xyxy": [5., 4., 52., 52.]}]}}
    return ([image], [target], [metadata])


def test_synthetic(model, optimizer, device):
    original_sizes = model.transform.min_size, model.transform.max_size
    model.transform.min_size, model.transform.max_size = (64,), 96
    try:
        model.train()
        images, targets = prepared_batch(synthetic_batch(), device)
        losses = model(images, targets)
        total = sum(losses.values())
        assert torch.isfinite(total)
        total.backward()
        assert bool(model.head.classification_head.cls_logits.weight.grad.isfinite().all())
        optimizer.zero_grad(set_to_none=True)
    finally:
        model.transform.min_size, model.transform.max_size = original_sizes
    return {key: float(value.detach()) for key, value in losses.items()}


def smoke_config(config, device):
    config = dict(config, log_every_updates=1)
    if device.type == "cpu":
        config.update(min_size=384, max_size=640, workers=0, amp="off")
        torch.set_num_threads(min(8, torch.get_num_threads()))
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--wandb-offline", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    config = smoke_config(read_config(), device)
    configure_project_storage(config["storage"])
    seed = config["seeds"][0]
    manifest_hash = verify_release()
    train = DetectionDataset("visdrone2019", "train", "retinanet_resnet50_fpn")
    val = DetectionDataset("visdrone2019", "val", "retinanet_resnet50_fpn")
    assert (len(train), len(val)) == (6458, 548)
    train_indices, max_train = sample_indices(train)
    val_indices, max_val = sample_indices(val)
    short_train = Subset(train, train_indices)
    short_val = Subset(val, val_indices[:2])
    root = Path(config["storage"]) / "smoke" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root.mkdir(parents=True)
    crop_samples = list(dict.fromkeys((*train_indices, *range(12))))
    crop_samples = [index for index in crop_samples if train.rows[index]["annotation_status"] == "partial_gt"][:3]
    summary = dict(status="PASS", device=args.device, config=config, manifest_sha256=manifest_hash,
                   train_ids=[train.rows[i]["image_id"] for i in train_indices],
                   validation_ids=[val.rows[i]["image_id"] for i in val_indices[:2]],
                   max_boxes_train=max_train, max_boxes_validation=max_val, experiments={})
    hashes = set()
    for experiment in EXPERIMENTS:
        seed_everything(seed)
        model = make_model(config, experiment)
        initial = initialization_hash(model)
        hashes.add(initial)
        model.to(device)
        optimizer, schedule = optimizer_and_schedule(model, config, 2)
        amp = amp_setup(config, device)
        identity = dict(experiment=experiment, seed=seed, config=config, initialization_sha256=initial,
                        manifest_sha256=manifest_hash, smoke=True)
        directory = root / experiment
        log = RunLog(directory, identity, offline=args.wandb_offline)
        try:
            synthetic = test_synthetic(model, optimizer, device)
            # The same seed, real samples and two optimizer updates are used for all variants.
            seed_everything(seed + 1)
            loader = data_loader(short_train, config, seed + 1, device, shuffle=True)
            updates, stats = train_epoch(model, loader, optimizer, schedule, config, device, amp, log, 1, 0)
            assert updates == 1
            assert stats["positive_anchors"] > 0 and stats["background_anchors"] > 0
            assert (stats["masked_pixels"] > 0) == (experiment == "IG02")
            assert (stats["removed_background_anchors"] > 0) == (experiment == "IG03")
            validation_loader = data_loader(short_val, config, seed, device)
            scores = validation(model, validation_loader, config, device)
            assert scores["all"]["images"] == len(short_val)
            log.log("validation", epoch=1, updates=updates, metrics=scores)
            if experiment == "IG02":
                summary["mask_previews"] = preview(model, train, crop_samples, root, device)
                assert len(summary["mask_previews"]) >= 2
            checkpoint = directory / "technical-smoke.pt"
            save_checkpoint(checkpoint, model, optimizer, schedule, amp[2], identity, 1, updates, 0.0)
            log.log("checkpoint", path=str(checkpoint), epoch=1, updates=updates)
            after_step = initialization_hash(model)
            del model, optimizer, schedule
            if device.type == "cuda":
                torch.cuda.empty_cache()
            seed_everything(seed)
            restored = make_model(config, experiment).to(device)
            optimizer, schedule = optimizer_and_schedule(restored, config, 2)
            amp = amp_setup(config, device)
            epoch, update, _ = load_checkpoint(checkpoint, restored, optimizer, schedule, amp[2], identity)
            assert (epoch, update) == (1, 1)
            assert initialization_hash(restored) == after_step
            assert schedule.last_epoch == update and bool(optimizer.state)
            checkpoint.unlink()
            seed_everything(seed + 2)
            resumed = Subset(short_train, [0])
            loader = data_loader(resumed, config, seed + 2, device)
            log.log("resume_test", epoch=1, updates=update, restored_sha256=after_step)
            final_updates, _ = train_epoch(restored, loader, optimizer, schedule, config, device, amp, log, 2, update)
            assert final_updates == 2 and initialization_hash(restored) != after_step
            summary["experiments"][experiment] = dict(status="PASS", synthetic_losses=synthetic, training=stats,
                                                       validation_images=len(short_val), init_sha256=initial,
                                                       optimizer_updates=final_updates, checkpoint_restore="PASS")
            print(experiment, "PASS", stats, flush=True)
            del restored, optimizer, schedule
        finally:
            log.close()
    assert len(hashes) == 1, "Paired initialization differs"
    paired = [summary["experiments"][name]["training"] for name in EXPERIMENTS]
    assert all(len({row[key] for row in paired}) == 1 for key in
               ("positive_anchors", "background_anchors", "matcher_ignore_anchors"))
    summary["initialization_sha256"] = hashes.pop()
    (root / "smoke.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Smoke results: {root}", flush=True)


if __name__ == "__main__":
    main()
