"""Build an AMP recovery source release while preserving the existing v1 ZIP."""
import argparse
from pathlib import Path
import shutil
from zipfile import ZIP_STORED, ZipFile

from detection_data.sources import ROOT, sha256

V1_SHA256 = "404b96457ff3e7f9c6e68ea561dad14c5f186dbddf6069493fd6c8b8a108c22d"
CHANGED = (
    "kaggle_baselines/train.py", "kaggle_baselines/windows.py", "kaggle_baselines/amp_recovery.py",
    "tests/test_amp_recovery.py",
    "kaggle_baselines/notebooks/M01_SlidingWindow.ipynb",
    "kaggle_baselines/notebooks/M04_FCOS.ipynb",
    "kaggle_baselines/notebooks/M05_FasterRCNN.ipynb",
)
LEGACY_NOTEBOOK = "kaggle_baselines/notebooks/M02_SSD300.ipynb"


def build(old, new):
    if old.resolve() == new.resolve() or new.exists():
        raise FileExistsError("Choose a new source ZIP path")
    if sha256(old) != V1_SHA256:
        raise ValueError("Legacy package differs from the pinned SSD v1 source")
    if shutil.disk_usage(new.parent).free < old.stat().st_size + 64 * 1024**2:
        raise OSError("Insufficient disk for the new package")

    temporary = new.with_suffix(".partial")
    with ZipFile(old) as baseline, ZipFile(temporary, "x", compression=ZIP_STORED) as archive:
        for name in baseline.namelist():
            if name not in CHANGED and name != LEGACY_NOTEBOOK:
                with baseline.open(name) as inp, archive.open(name, "w") as out:
                    shutil.copyfileobj(inp, out, length=1024 * 1024)
        for name in CHANGED:
            archive.write(ROOT / name, name)
        archive.writestr("AMP_RECOVERY_VERSION.txt", "v2 - use for newly started runs only\n")
    with ZipFile(old) as baseline, ZipFile(temporary) as archive:
        expected = (set(baseline.namelist()) - {LEGACY_NOTEBOOK}) | set(CHANGED) | {"AMP_RECOVERY_VERSION.txt"}
        if set(archive.namelist()) != expected or archive.testzip() is not None:
            raise ValueError("Corrupt source package")
        for name in expected - set(CHANGED) - {"AMP_RECOVERY_VERSION.txt"}:
            if (archive.getinfo(name).CRC, archive.getinfo(name).file_size) != (
                    baseline.getinfo(name).CRC, baseline.getinfo(name).file_size):
                raise ValueError(f"Unchanged source or weight differs: {name}")
    temporary.replace(new)
    if sha256(old) != V1_SHA256:
        raise ValueError("Legacy source package changed unexpectedly")
    print(f"{new}: {new.stat().st_size:,} bytes, SHA-256 {sha256(new)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy_zip", type=Path)
    parser.add_argument("new_zip", type=Path)
    args = parser.parse_args()
    build(args.legacy_zip, args.new_zip)
