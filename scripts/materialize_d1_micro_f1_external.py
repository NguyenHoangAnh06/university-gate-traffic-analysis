"""Materialize fixed-camera night data for COCO-only D1 cross-location checks."""
import csv
from datetime import datetime
from zipfile import ZipFile

from materialize_b3_rlivit_mix import CACHE, ROOT, export_rgb
from probe_d1_micro_f1_thresholds import REPORT

DEST = REPORT / "rlivit_more_cameras"


def main():
    images, labels = DEST / "images", DEST / "labels"
    images.mkdir(exist_ok=True)
    labels.mkdir(exist_ok=True)
    with (ROOT / "rgb_manifest.csv").open(encoding="utf-8-sig") as handle:
        rows = [row for row in csv.DictReader(handle)
                if row["location"] in {"3", "7"} and row["lighting"] == "night"]
    if len(rows) != 564:
        raise ValueError(f"Unexpected R-LiViT selection: {len(rows)}")
    manifest = []
    try:
        with ZipFile(CACHE / "R-LiViT_RGB-T.zip") as bundle:
            for index, row in enumerate(rows, 1):
                stem = export_rgb(bundle, row, images, labels)
                manifest.append(dict(row, frame=stem, image=str(images / f"{stem}.png")))
                if index % 20 == 0:
                    progress(f"Extracting {index}/{len(rows)} frames")
        with (DEST / "manifest.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(manifest[0]))
            writer.writeheader()
            writer.writerows(manifest)
        progress(f"Complete: {len(manifest)}/{len(rows)} frames and annotations")
    except Exception:
        progress(f"Failed after {len(manifest)}/{len(rows)} frames. See stderr.log.")
        raise


def progress(message):
    (DEST / "PROGRESS.md").write_text(
        f"# R-LiViT locations 3 and 7\n\n{message} · {datetime.now().astimezone().isoformat(timespec='seconds')}\n\n[Errors](stderr.log)\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
