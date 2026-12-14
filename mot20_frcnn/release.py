"""Package and verify the independent MOT20 Faster R-CNN source release."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
VERSION = "mot20-frcnn-positive-only-v1"
MANIFEST = "MOT20_FRCNN_SOURCE.json"
REFERENCE = "MOT20_FRCNN_BASELINE_REFERENCE.json"
SUPPORT = (
    "audit_datasets.py", "dataset_status.py", "detection_data/dataset.py", "detection_data/sources.py",
    "kaggle_baselines/amp_recovery.py", "kaggle_baselines/data.py", "kaggle_baselines/ignore.py",
    "kaggle_baselines/models.py", "kaggle_baselines/runtime.py", "kaggle_baselines/train.py",
    "kaggle_baselines/windows.py", "kaggle_baselines/configs/fasterrcnn_resnet50_fpn.json",
    "kaggle_baselines/configs/retinanet_reference.json", "kaggle_baselines/tools/restore_mot20_annotations.py",
    "p05/config.json", "p05/evaluation.py", "p05/model.py", "p05/numerics.py", "p05/pipeline.py", "p05/storage.py",
)
AUDIT = "outputs/fasterrcnn_resnet50_fpn-amp-recovery-ddp-autobatch/source_v6_verified.json"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_source(root=ROOT, *, v6_source=None):
    root = Path(root)
    lock = read_json(root / MANIFEST)
    if lock["version"] != VERSION or REFERENCE not in lock["files"]:
        raise ValueError("Unexpected source release")
    for name, digest in lock["files"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Source SHA-256 differs: {name}")
    reference = read_json(root / REFERENCE)
    v6 = None
    if v6_source is not None:
        v6_source = Path(v6_source)
        v6 = {}
        for name, info in reference["m05_ddp_v6"]["staged_files"].items():
            actual = sha256(v6_source / name)
            if actual != info["after"]:
                raise ValueError(f"M05 DDP V6 SHA-256 differs: {name}")
            v6[name] = actual
    return dict(version=VERSION, manifest_sha256=sha256(root / MANIFEST),
                v6_staged_files_verified=v6)


def build(output, patch_audit):
    paths = [*SUPPORT, "tests/test_mot20_partial.py", "tests/test_mot20_mount.py",
             "kaggle_baselines/migration/source_pins.json",
             *(path.relative_to(ROOT).as_posix() for path in (ROOT / "mot20_frcnn").iterdir()
               if path.is_file() and path.suffix in {".py", ".md"})]
    files = {name: (ROOT / name).read_bytes() for name in paths}
    v2 = read_json(ROOT / "kaggle_baselines/migration/source_pins.json")["v2"]
    differences = {name: dict(expected=v2["files"][name], actual=hashlib.sha256(files[name]).hexdigest())
                   for name in SUPPORT if name in v2["files"]
                   and hashlib.sha256(files[name]).hexdigest() != v2["files"][name]}
    if set(differences) - {"audit_datasets.py"}:
        raise ValueError(f"Unexpected AMP Recovery V2 dependencies differ: {sorted(differences)}")
    patch = read_json(patch_audit)
    v6 = read_json(ROOT / AUDIT)
    reference = dict(amp_v2=v2, local_dependency_differences=differences, m05_ddp_v6=v6,
                     p04_patch_archive=patch["patch"], p04_patch_annotations={
                         name: item["sha256"] for name, item in patch["annotations"].items()})
    files[REFERENCE] = (json.dumps(reference, indent=2, sort_keys=True) + "\n").encode()
    lock = dict(version=VERSION, files={name: hashlib.sha256(blob).hexdigest() for name, blob in files.items()})
    files[MANIFEST] = (json.dumps(lock, indent=2, sort_keys=True) + "\n").encode()
    if output.exists():
        raise FileExistsError(output)
    partial = output.with_suffix(".partial")
    with ZipFile(partial, "x") as archive:
        for name, blob in sorted(files.items()):
            entry = ZipInfo(name)
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, blob)
    with ZipFile(partial) as archive:
        if set(archive.namelist()) != set(files) or archive.testzip() is not None:
            raise ValueError("Invalid source archive membership or CRC")
        for name, blob in files.items():
            if archive.read(name) != blob:
                raise ValueError(f"Source ZIP mismatch: {name}")
    partial.replace(output)
    digest = sha256(output)
    with output.with_suffix(".sha256").open("x", encoding="utf-8") as stream:
        stream.write(f"{digest}  {output.name}\n")
    return dict(zip=output.name, bytes=output.stat().st_size, sha256=digest,
                source_manifest_sha256=hashlib.sha256(files[MANIFEST]).hexdigest(), entries=len(files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--patch-audit", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.output, args.patch_audit), indent=2))
