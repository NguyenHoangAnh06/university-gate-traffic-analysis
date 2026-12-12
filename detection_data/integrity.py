"""Lock audited sources and verify them again after derivation."""

import hashlib
import json
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath

from detection_data.sources import ROOT, audit_key, groups, image_inventory, locations, rel


def check_image(item):
    data = (ROOT / item["path"]).read_bytes()
    return len(data) == item["bytes"] and hashlib.sha256(data).hexdigest() == item["sha256"]


def annotation_digest(path, zip_entry):
    digest, crc = hashlib.sha256(), 0
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
            crc = zlib.crc32(chunk, crc)
    if path.stat().st_size != zip_entry.file_size or crc != zip_entry.CRC:
        raise RuntimeError(f"GT differs from source archive: {path}")
    return digest.hexdigest()


def snapshot():
    result, inventories = {}, {}
    archives = ROOT / "data/_archives/detection"
    with ThreadPoolExecutor(max_workers=8) as pool:
        for dataset, split in groups():
            key = audit_key(dataset, split)
            directory, gt = locations(dataset, split)
            inventory = image_inventory(dataset, split)
            actual = sorted(rel(path) for path in directory.glob("*.jpg"))
            expected = sorted(item["path"] for item in inventory)
            if actual != expected or len(expected) != len(set(expected)):
                raise RuntimeError(f"Image membership differs from audit: {key}")
            if any("error" in item or "wh" not in item for item in inventory):
                raise RuntimeError(f"Image audit needs review: {key}")
            for start in range(0, len(inventory), 1024):
                batch = inventory[start:start + 1024]
                for item, match in zip(batch, pool.map(check_image, batch)):
                    if not match:
                        raise RuntimeError(f"Source image differs from audited bytes: {item['path']}")
            gt_hashes = {}
            if gt is not None:
                filename = f"bdd100k-{split}.zip" if dataset == "bdd100k" else f"VisDrone2019-DET-{split}.zip"
                with zipfile.ZipFile(archives / filename) as archive:
                    suffix = ".json" if dataset == "bdd100k" else ".txt"
                    members = {PurePosixPath(info.filename).name: info for info in archive.infolist()
                               if PurePosixPath(info.filename).suffix == suffix}
                    files = [gt] if gt.is_file() else sorted(gt.glob("*.txt"))
                    if {file.name for file in files} != members.keys():
                        raise RuntimeError(f"GT membership differs from archive: {key}")
                    gt_hashes = {rel(file): annotation_digest(file, members[file.name]) for file in files}
            digest = hashlib.sha256()
            for item in sorted(inventory, key=lambda image: image["path"]):
                digest.update(json.dumps([item["path"], item["sha256"]], separators=(",", ":")).encode())
                digest.update(b"\n")
            result[key] = {"images": len(inventory), "ordered_image_path_sha256_digest": digest.hexdigest(),
                           "annotation_sha256": gt_hashes}
            inventories[dataset, split] = inventory
            print(f"Locked {key}: {len(inventory):,} JPEGs, {len(gt_hashes):,} source annotation files", flush=True)
    return result, inventories
