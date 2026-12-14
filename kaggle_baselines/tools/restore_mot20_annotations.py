"""Restore the indexed MOT20 gzip files from a read-only Kaggle Input."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def restore(mount, overlay):
    mount, overlay = Path(mount).resolve(), Path(overlay).resolve()
    if overlay.is_relative_to(mount) or mount.is_relative_to(overlay):
        raise ValueError("Use a separate writable directory for the MOT20 overlay")
    lock = json.loads((mount / "build_manifest.json").read_text(encoding="utf-8"))["sha256"]
    for kind in ("annotations", "manifests"):
        directory = overlay / "mot20" / kind
        if directory.resolve() != directory:
            raise ValueError(f"Unexpected link in overlay directory: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mot20-", dir=overlay) as tmp:
        for split in ("train", "val"):
            for kind, filename in (("manifests", f"{split}.jsonl"), ("annotations", f"{split}.jsonl.gz")):
                relative = f"mot20/{kind}/{filename}"
                source, target = mount / relative, overlay / relative
                if target.is_file() and not target.is_symlink() and sha256(target) == lock[relative]:
                    continue
                temporary = Path(tmp) / filename
                if kind == "manifests":
                    shutil.copyfile(source, temporary)
                else:
                    with source.with_suffix(".b64").open("rb") as inp, temporary.open("wb") as out:
                        for block in iter(lambda: inp.read(1024 * 1024), b""):
                            out.write(base64.b64decode(block, validate=True))
                if sha256(temporary) != lock[relative]:
                    raise ValueError(f"MOT20 checksum mismatch: {relative}")
                temporary.replace(target)
    return overlay


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mount", type=Path)
    parser.add_argument("overlay", type=Path)
    args = parser.parse_args()
    print(restore(args.mount, args.overlay))
