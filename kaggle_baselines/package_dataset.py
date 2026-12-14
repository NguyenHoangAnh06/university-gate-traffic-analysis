"""Create and verify a single Kaggle ZIP64 dataset from the approved local release."""
import argparse
import base64
from collections import Counter
from io import BytesIO
import hashlib
import json
from pathlib import Path, PureWindowsPath
import shutil
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from PIL import Image

from detection_data.dataset import annotation_record
from detection_data.sources import BDD, CLASSES, OUTPUT, VIS, sha256
from kaggle_baselines.data import GROUPS, ImageRoots, release_files, selected_rows

CHECKS = "checksums/dataset_integrity.json"
ANNOTATION_TRANSPORT = "p04-annotation-patch-manifest.json"


def image_name(source, split, row):
    return f"images/{source}/{split}/{PureWindowsPath(row['source_image_path']).name}"


def dataset_root(root):
    return ImageRoots({(source, split): root / "images" / source / split for source, split in GROUPS})


def inspect_annotations(root):
    ids, numeric_ids = set(), set()
    hashes = {"train": set(), "val": set()}
    duplicate_val = 0
    stats = {}
    entries = {}
    for source, split in GROUPS:
        boxes, regions, states = Counter(), Counter(), Counter()
        rows = selected_rows(root, source, split)
        with (root / source / "annotations" / f"{split}.jsonl.gz").open("rb") as input_file:
            for row in rows:
                identifier, number, digest = row["image_id"], row["numeric_image_id"], row["sha256"]
                name = image_name(source, split, row)
                if (identifier in ids or number in numeric_ids or name in entries
                        or (row["dataset"], row["split"]) != (source, split)):
                    raise ValueError(f"Duplicate identity or wrong split: {identifier}")
                ids.add(identifier)
                numeric_ids.add(number)
                if digest in hashes[split]:
                    if split == "train":
                        raise ValueError(f"Duplicate Train JPEG: {identifier}")
                    duplicate_val += 1
                hashes[split].add(digest)
                annotation = annotation_record(input_file, row)
                states[row["annotation_status"]] += 1
                for key in ("positive_annotations", "ignore_regions"):
                    for item in annotation[key]:
                        x1, y1, x2, y2 = item["bbox_xyxy"]
                        if not (0 <= x1 < x2 <= row["width"] and 0 <= y1 < y2 <= row["height"]):
                            raise ValueError(f"Invalid active box: {identifier}")
                        if key == "positive_annotations":
                            mapped = (BDD.get(item["source_class_name"]) if source == "bdd100k"
                                      else VIS.get(item["source_class_id"]))
                            if mapped is None or item["class_id"] != mapped:
                                raise ValueError(f"Class mapping differs: {identifier}")
                            boxes[CLASSES[mapped]] += 1
                        elif source != "visdrone2019" or item["source_class_id"] != 0 or item["source_score"] != 0:
                            raise ValueError(f"Invalid active Ignore Region: {identifier}")
                regions["ignore_regions"] += len(annotation["ignore_regions"])
                regions["images_with_ignore"] += bool(annotation["ignore_regions"])
                regions["invalid_annotations"] += len(annotation["invalid_annotations"])
                regions["other_annotations"] += len(annotation["other_annotations"])
                regions["id11"] += sum(item["source_class_id"] == 11 for item in annotation["other_annotations"])
                entries[name] = row
        stats[f"{source}/{split}"] = dict(images=len(rows), boxes=sum(boxes.values()), classes=dict(boxes),
                                              annotation_status=dict(states), **regions)
    if hashes["train"] & hashes["val"]:
        raise ValueError("Found byte-identical Train and Validation JPEG")
    return entries, dict(splits=stats, duplicate_train=0, duplicate_validation=duplicate_val,
                         exact_train_validation_overlap=0)


def transport_entries(patch, files):
    with ZipFile(patch) as archive:
        transport = json.loads(archive.read(ANNOTATION_TRANSPORT))
        annotations = {name for name in files if name.endswith(".jsonl.gz")}
        if (transport["release_sha256"] != files["build_manifest.json"]["sha256"]
                or set(transport["files"]) != annotations):
            raise ValueError("Annotation transport is for a different release")
        entries = [ANNOTATION_TRANSPORT]
        for name in sorted(annotations):
            source, _, filename = name.split("/")
            encoded = f"{source}-{filename.removesuffix('.gz')}.b64"
            if transport["files"][name] != dict(**files[name], base64=encoded):
                raise ValueError(f"Annotation transport metadata differs: {name}")
            if archive.getinfo(encoded).file_size != 4 * ((files[name]["bytes"] + 2) // 3):
                raise ValueError(f"Unexpected Base64 length: {encoded}")
            entries.append(encoded)
    return transport, entries


def verify_transport(archive, transport):
    for name, item in transport["files"].items():
        digest = hashlib.sha256()
        size = 0
        with archive.open(item["base64"]) as stream:
            while chunk := stream.read(1024 * 1024):
                decoded = base64.b64decode(chunk, validate=True)
                digest.update(decoded)
                size += len(decoded)
        if size != item["bytes"] or digest.hexdigest() != item["sha256"]:
            raise ValueError(f"Archived annotation transport differs: {name}")


def build(root, output, references, notices, *, annotation_patch=None):
    files = release_files(root)
    ref = json.loads(references.read_text(encoding="utf-8"))
    if ref["release_sha256"] != files["build_manifest.json"]["sha256"]:
        raise ValueError("Run reference release differs")
    for name, item in ref["files"].items():
        if name in files and (files[name]["sha256"] != item["sha256"] or sha256(Path(item["path"])) != item["sha256"]):
            raise ValueError(f"Run reference differs: {name}")
    entries, evidence = inspect_annotations(root)
    roots = ImageRoots.local()
    paths = {name: roots.folders[row["dataset"], row["split"]] / PureWindowsPath(row["source_image_path"]).name
             for name, row in entries.items()}
    sizes = Counter()
    for name, row in entries.items():
        sizes[f"{row['dataset']}/{row['split']}"] += paths[name].stat().st_size
    for key, part in evidence["splits"].items():
        part["jpeg_bytes"] = sizes[key]
        source, split = key.split("/")
        expect = ref.get("train_images" if split == "train" else "validation_images", {})
        if expect and part["images"] != expect[source]:
            raise ValueError(f"Run image count differs: {key}")
    direct_files = files
    transport = None
    encoded = []
    if annotation_patch:
        transport, encoded = transport_entries(annotation_patch, files)
        direct_files = {name: item for name, item in files.items() if name not in transport["files"]}
        evidence["annotation_transport"] = {"format": "base64", "manifest": ANNOTATION_TRANSPORT,
                                            "files": transport["files"]}
    total = sum(sizes.values()) + sum(item["bytes"] for item in direct_files.values())
    if annotation_patch:
        total += annotation_patch.stat().st_size
    if shutil.disk_usage(output.parent).free < total + 512 * 1024**2:
        raise OSError(f"Insufficient disk for {total:,} payload bytes")
    if output.exists():
        raise FileExistsError(output)
    evidence.update(jpeg_sha256="verified during copy and after ZIP reread", metadata=files,
                    release_sha256=ref["release_sha256"])
    temporary = output.with_suffix(".partial")
    with ZipFile(temporary, "x", compression=ZIP_STORED, allowZip64=True) as archive:
        for name in direct_files:
            archive.write(root / name, name)
        if annotation_patch:
            with ZipFile(annotation_patch) as patch:
                for name in encoded:
                    member = ZipInfo(name)
                    member.compress_type = ZIP_DEFLATED
                    member.external_attr = 0o100644 << 16
                    with patch.open(name) as inp, archive.open(member, "w") as out:
                        shutil.copyfileobj(inp, out, length=1024 * 1024)
        for path in notices:
            archive.write(path, "metadata/" + path.name)
        for name, row in entries.items():
            jpeg = paths[name].read_bytes()
            if hashlib.sha256(jpeg).hexdigest() != row["sha256"]:
                raise ValueError(f"Local JPEG differs: {name}")
            with Image.open(BytesIO(jpeg)) as decoded:
                if decoded.size != (row["width"], row["height"]) or decoded.format != "JPEG":
                    raise ValueError(f"Source JPEG dimensions or format differ: {name}")
                decoded.verify()
            archive.writestr(name, jpeg)
        archive.writestr(CHECKS, json.dumps(evidence, indent=2) + "\n")
    with ZipFile(temporary) as archive:
        if len(archive.infolist()) != len(entries) + len(direct_files) + len(encoded) + len(notices) + 1:
            raise ValueError("Unexpected ZIP member count")
        for name, row in entries.items():
            with archive.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError(f"Archived JPEG differs: {name}")
        for name, item in direct_files.items():
            with archive.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError(f"Archived metadata differs: {name}")
        if transport:
            if json.loads(archive.read(ANNOTATION_TRANSPORT)) != transport:
                raise ValueError("Archived annotation transport manifest differs")
            verify_transport(archive, transport)
        for path in notices:
            if archive.read("metadata/" + path.name) != path.read_bytes():
                raise ValueError(f"Archived notice differs: {path}")
    temporary.replace(output)
    evidence.update(archive_bytes=output.stat().st_size, archive_sha256=sha256(output))
    output.with_name("dataset_integrity.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--notice", type=Path, action="append", required=True)
    parser.add_argument("--annotation-patch", type=Path, help="Embed the locked annotation transport")
    args = parser.parse_args()
    print(json.dumps(build(OUTPUT, args.output, args.references, args.notice,
                           annotation_patch=args.annotation_patch), indent=2))
