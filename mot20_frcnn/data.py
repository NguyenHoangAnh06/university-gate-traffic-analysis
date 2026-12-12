"""Read the existing dataset mounts and verify their immutable release identities."""

import base64
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from torch.utils.data import ConcatDataset

from detection_data.dataset import DetectionDataset
from detection_data.sources import sha256
from kaggle_baselines.data import ImageRoots, METADATA, RELEASE, reader, release_files
from kaggle_baselines.train import datasets as p04_datasets
from kaggle_baselines.tools.restore_mot20_annotations import restore as restore_mot20
from mot20_frcnn.loss import MODEL, PEDESTRIAN_ID

MOT20_RELEASE = "196d573b2521d6d2d953f4ddeac31972f53e5bea68d496b1a78337a758ad468a"
MOT20_TRANSPORT = {
    "train": "b0872819995fd3eabec8e3c375ead7dc3b2bd41001645da3d0609298b7e16552",
    "val": "f3392256de122623c21a524d65027e4380154f1a49f126c34bce20920d353029",
}
PATCH_MARKER = "p04-annotation-patch-manifest.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def restore_p04(original, patch, overlay):
    original, patch, overlay = (Path(root).resolve() for root in (original, patch, overlay))
    if any(overlay.is_relative_to(root) or root.is_relative_to(overlay) for root in (original, patch)):
        raise ValueError("The P04 overlay must be separate from both inputs")
    if sha256(original / "build_manifest.json") != RELEASE:
        raise ValueError("Unexpected P04 release")
    original_hashes = read_json(original / "build_manifest.json")["sha256"]
    transport = read_json(patch / PATCH_MARKER)
    annotations = {name for name in METADATA if name.endswith(".gz")}
    if transport["release_sha256"] != RELEASE or set(transport["files"]) != annotations:
        raise ValueError("Unexpected P04 patch membership")
    overlay.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix=".p04-", dir=overlay) as work:
        for name in METADATA:
            expected = RELEASE if name == "build_manifest.json" else original_hashes[name]
            target = overlay / name
            if target.resolve() != target:
                raise ValueError(f"Unexpected link in P04 overlay: {target}")
            draft = Path(work) / "artifact"
            if name in annotations:
                source, _, file = name.split("/")
                filename = f"{source}-{file.removesuffix('.gz')}.b64"
                spec = transport["files"][name]
                size = spec["bytes"]
                encoded = patch / filename
                if (spec["sha256"] != expected or spec["base64"] != filename or
                        type(size) is not int or size <= 0 or encoded.stat().st_size != 4 * ((size + 2) // 3)):
                    raise ValueError(f"Invalid P04 patch entry: {name}")
                # Validate the bytes from this mount, even if there is an existing overlay.
                with encoded.open("rb") as inp, draft.open("wb") as out:
                    for block in iter(lambda: inp.read(1024 * 1024), b""):
                        out.write(base64.b64decode(block, validate=True))
                if draft.stat().st_size != size:
                    raise ValueError(f"Invalid P04 decoded size: {name}")
            else:
                shutil.copyfile(original / name, draft)
            if sha256(draft) != expected:
                raise ValueError(f"P04 checksum mismatch: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            draft.replace(target)
    release_files(overlay)
    return overlay


@dataclass(frozen=True)
class Inputs:
    p04_processed: Path
    p04_images: ImageRoots
    mot20_processed: Path
    mot20_images: Path

    @classmethod
    def kaggle(cls, p04, patch, mot20, scratch):
        scratch = Path(scratch).resolve()
        p04, mot20 = Path(p04).resolve(), Path(mot20).resolve()
        if sha256(mot20 / "build_manifest.json") != MOT20_RELEASE:
            raise ValueError("Unexpected MOT20 S5 release")
        for split, digest in MOT20_TRANSPORT.items():
            if sha256(mot20 / "mot20" / "annotations" / f"{split}.jsonl.b64") != digest:
                raise ValueError(f"Unexpected MOT20 S5 annotation transport: {split}")
        p04_processed = restore_p04(p04, patch, scratch / "p04")
        mot20_processed = restore_mot20(mot20, scratch / "mot20")
        images = ImageRoots({(source, split): p04 / "images" / source / split
                             for source in ("bdd100k", "visdrone2019") for split in ("train", "val")})
        return cls(p04_processed, images, mot20_processed, mot20)

    def verify(self):
        p04_files = release_files(self.p04_processed)
        lock_file = self.mot20_images / "build_manifest.json"
        if sha256(lock_file) != MOT20_RELEASE:
            raise ValueError("Unexpected MOT20 S5 build manifest")
        hashes = read_json(lock_file)["sha256"]
        for name in ("class_mapping.json", "dataset_metadata.json", "dataset_schema.json",
                     *(f"mot20/{folder}/{split}.{extension}" for folder, extension in
                       (("manifests", "jsonl"), ("annotations", "jsonl.gz")) for split in ("train", "val"))):
            root = self.mot20_processed if name.startswith("mot20/") else self.mot20_images
            if sha256(root / name) != hashes[name]:
                raise ValueError(f"MOT20 checksum mismatch: {name}")
        mapping = read_json(self.mot20_images / "class_mapping.json")
        if (mapping["classes"] != read_json(self.p04_processed / "class_mapping.json")["classes"] or
                mapping["mot20"] != {"1": PEDESTRIAN_ID} or
                read_json(self.mot20_images / "dataset_metadata.json")["annotated_class_ids"] != [PEDESTRIAN_ID]):
            raise ValueError("MOT20 mapping or pedestrian-only scope differs from P04")
        return dict(p04=RELEASE, mot20=MOT20_RELEASE, p04_files=p04_files)


def datasets(inputs, config):
    """A logical manifest leaves source paths, offsets, IDs and evaluation order intact."""
    identities = inputs.verify()
    p04_train, p04_val, stats = p04_datasets(MODEL, config, inputs.p04_processed, inputs.p04_images)
    mot = {split: DetectionDataset("mot20", split, MODEL, inputs.mot20_processed, inputs.mot20_images)
           for split in ("train", "val")}
    if [len(data) for data in mot.values()] != [1144, 643]:
        raise ValueError("Unexpected MOT20 S5 membership")
    seen_ids, seen_numbers = set(), set()
    p04_hashes = set()
    for data in (*p04_train.datasets, *p04_val.values(), *mot.values()):
        ordered = hashlib.sha256()
        for row in data.rows:
            identifier, numeric, digest = row["image_id"], row["numeric_image_id"], row["sha256"]
            if identifier in seen_ids or numeric in seen_numbers:
                raise ValueError(f"ID collision in the combined manifest: {identifier}")
            seen_ids.add(identifier)
            seen_numbers.add(numeric)
            if row["dataset"] == "mot20":
                if (row["annotated_class_ids"] != [PEDESTRIAN_ID] or digest in p04_hashes):
                    raise ValueError(f"Unexpected scope or P04 collision: {identifier}")
            else:
                p04_hashes.add(digest)
            ordered.update(f"{identifier} {digest}\n".encode())
        first = data.rows[0]
        key = f"{first['dataset']}/{first['split']}"
        identities[key] = dict(images=len(data), ordered_id_sha256=ordered.hexdigest())
    stats["mot20"] = {"source_images": len(mot["train"])}
    return ConcatDataset([*p04_train.datasets, mot["train"]]), p04_val, mot["val"], stats, identities
