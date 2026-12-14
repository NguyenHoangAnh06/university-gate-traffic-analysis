"""Audit and transport the four locked P04 multi-member gzip annotations."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import zlib
from zipfile import ZIP_DEFLATED, ZipFile

from detection_data.dataset import manifest_rows
from detection_data.sources import OUTPUT
from kaggle_baselines.data import GROUPS, RELEASE, release_files

OBSERVED = {("bdd100k", "train"): 5637, ("bdd100k", "val"): 23923,
            ("visdrone2019", "train"): 20026, ("visdrone2019", "val"): 29801}
MANIFEST = "p04-annotation-patch-manifest.json"
ENCODE_CHUNK = 3 * 256 * 1024
DECODE_CHUNK = 1024 * 1024


def audit(source, split, path):
    all_rows = list(manifest_rows(source, split, OUTPUT))
    rows = sorted((row for row in all_rows if row["annotation_offset"] is not None),
                  key=lambda row: row["annotation_offset"])
    offset = 0
    total_bytes = 0
    stats = dict(gzip_members=0, annotation_records=0, records_without_annotation=len(all_rows) - len(rows),
                 selected_records=0, all_bounding_boxes=0, selected_bounding_boxes=0,
                 all_valid_gt=0, selected_valid_gt=0, all_valid_ignore=0, selected_valid_ignore=0,
                 selected_images_with_ignore=0, all_degenerate_ignore=0, selected_degenerate_ignore=0)
    with path.open("rb") as stream:
        for row in rows:
            size = row["annotation_length"]
            if row["annotation_offset"] != offset or size <= 0:
                raise ValueError(f"Discontinuous gzip offsets: {path} at {offset}")
            compressed = stream.read(size)
            inflater = zlib.decompressobj(16 + zlib.MAX_WBITS)
            payload = inflater.decompress(compressed) + inflater.flush()
            if len(compressed) != size or not inflater.eof or inflater.unused_data or inflater.unconsumed_tail:
                raise ValueError(f"Expected exactly one complete gzip member: {path} at {offset}")
            record = json.loads(payload)
            if record["image_id"] != row["image_id"] or payload.count(b"\n") != 1 or not payload.endswith(b"\n"):
                raise ValueError(f"Expected exactly one matching JSONL record: {path} at {offset}")
            if offset == 0:
                stats.update(first_member_uncompressed_bytes=len(payload), first_member_compressed_bytes=size,
                             first_member_uncompressed_sha256=hashlib.sha256(payload).hexdigest(),
                             first_image_id=row["image_id"])
            valid_gt = len(record["positive_annotations"])
            valid_ignore = len(record["ignore_regions"])
            degenerate_ignore = sum(item["source_role"] == "ignore" for item in record["invalid_annotations"])
            box_count = sum(item["bbox_xyxy"] is not None for bucket in
                            ("positive_annotations", "ignore_regions", "other_annotations", "invalid_annotations")
                            for item in record[bucket])
            stats["gzip_members"] += 1
            stats["annotation_records"] += 1
            stats["all_bounding_boxes"] += box_count
            stats["all_valid_gt"] += valid_gt
            stats["all_valid_ignore"] += valid_ignore
            stats["all_degenerate_ignore"] += degenerate_ignore
            if row["included_in_split"]:
                stats["selected_records"] += 1
                stats["selected_bounding_boxes"] += box_count
                stats["selected_valid_gt"] += valid_gt
                stats["selected_valid_ignore"] += valid_ignore
                stats["selected_degenerate_ignore"] += degenerate_ignore
                stats["selected_images_with_ignore"] += bool(valid_ignore)
            offset += size
            total_bytes += len(payload)
        if stream.read(1) or offset != path.stat().st_size:
            raise ValueError(f"Unindexed gzip bytes: {path}")
    observed = OBSERVED[source, split]
    stats.update(uncompressed_bytes=total_bytes, kaggle_reported_bytes=observed,
                 matches_first_member_bytes=observed == stats["first_member_uncompressed_bytes"])
    return stats


def build(dataset_zip, references, output):
    locked = release_files(OUTPUT)
    running = json.loads(references.read_text(encoding="utf-8"))
    if running["release_sha256"] != RELEASE:
        raise ValueError("RetinaNet is using a different release")
    evidence, files = {}, {}
    with ZipFile(dataset_zip) as archive:
        for source, split in GROUPS:
            name = f"{source}/annotations/{split}.jsonl.gz"
            path = OUTPUT / name
            expected = locked[name]
            active = running["files"][name]
            with archive.open(name) as stream, Path(active["path"]).open("rb") as active_stream:
                zip_sha = hashlib.file_digest(stream, "sha256").hexdigest()
                active_sha = hashlib.file_digest(active_stream, "sha256").hexdigest()
            if not (zip_sha == active_sha == active["sha256"] == expected["sha256"]
                    and archive.getinfo(name).file_size == expected["bytes"]):
                raise ValueError(f"Annotation differs from the RetinaNet lock: {name}")
            files[name] = dict(**expected, base64=f"{source}-{split}.jsonl.b64")
            evidence[name] = dict(**expected, zip_bytes=archive.getinfo(name).file_size, zip_sha256=zip_sha,
                                  retinanet_sha256=active_sha, **audit(source, split, path))
    output = output.resolve()
    if shutil.disk_usage(output.parent).free < 2 * sum(item["bytes"] for item in files.values()):
        raise OSError("Insufficient free disk for the annotation patch")
    temporary = output.with_suffix(".partial")
    if output.exists():
        raise FileExistsError(output)
    with ZipFile(temporary, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr(MANIFEST, json.dumps(dict(release_sha256=RELEASE, files=files), indent=2) + "\n")
        for name, item in files.items():
            with (OUTPUT / name).open("rb") as inp, archive.open(item["base64"], "w") as out:
                while block := inp.read(ENCODE_CHUNK):
                    out.write(base64.b64encode(block))
    with ZipFile(temporary) as archive:
        for name, item in files.items():
            size = 0
            digest = hashlib.sha256()
            with archive.open(item["base64"]) as stream:
                while block := stream.read(DECODE_CHUNK):
                    raw = base64.b64decode(block, validate=True)
                    digest.update(raw)
                    size += len(raw)
            if size != item["bytes"] or digest.hexdigest() != item["sha256"]:
                raise ValueError(f"Patch round trip differs: {name}")
    temporary.replace(output)
    with output.open("rb") as stream:
        artifact = dict(bytes=output.stat().st_size, sha256=hashlib.file_digest(stream, "sha256").hexdigest())
    result = dict(release_sha256=RELEASE, annotations=evidence, patch=artifact)
    output.with_name("p04-annotation-patch-audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_zip", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.dataset_zip, args.references, args.output), indent=2))
