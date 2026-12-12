"""Compare local package manifests and extracted GT against original ZIP members."""

import csv
import hashlib
import json
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path, PurePosixPath

from scan_images import DATA, PROJECT, REPORT, STATS


def crc32(path):
    value = 0
    with path.open("rb") as file:
        while block := file.read(1024 * 1024):
            value = zlib.crc32(block, value)
    return value


def main():
    root = DATA / "_archives"
    manifests = [
        path for folder in (DATA / "BDD100K", DATA / "BDD100K/MOT", DATA / "VisDrone2019", DATA / "VisDrone2019/MOT")
        for path in folder.glob("*.verified.json")
    ]
    duplicates = defaultdict(list)
    with (REPORT / "issues/exact_duplicates_core.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            duplicates[row["group"]].append(row["image_path"])
    results = {}
    for manifest in sorted(manifests):
        info = json.loads(manifest.read_text(encoding="utf-8"))
        path = root / info["archive"]
        if not path.is_file():
            path = root / "detection" / info["archive"]
        row = results[path.name] = dict(source=info["source"], archive_exists=path.is_file(),
                                        size_matches=path.is_file() and path.stat().st_size == info["size"],
                                        historical_checksum=info["checksum"], historical_algorithm=info["algorithm"])
        if not path.is_file():
            continue
        row.update(entries=0, jpg_entries=0, gt_entries=0, zero_byte_file_entries=0, matched_content=0,
                   content_differences=[], check_examples=[], extra_local_gt=[])
        base = manifest.parent
        selected = {}
        if path.name.startswith("bdd100k-"):
            split = path.stem.split("-")[-1]
            selected.update({f.name: f for f in (base / split / "annotations").glob("*.json")})
            selected.update({Path(p).name: PROJECT / p for p in duplicates[f"BDD100K/DET/{split}"]})
            with path.open("rb") as file:
                row["current_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
            row["current_sha256_matches"] = row["current_sha256"] == info["checksum"]
        elif path.name.startswith("VisDrone2019-DET"):
            split = path.stem.removeprefix("VisDrone2019-DET-")
            selected.update({f.name: f for f in (base / path.stem / "annotations").glob("*.txt")})
            selected.update({Path(p).name: PROJECT / p for p in duplicates[f"VisDrone2019/DET/{split}"]})
        elif path.name.startswith("VisDrone2019-MOT"):
            selected.update({f.name: f for f in (base / path.stem / "annotations").glob("*.txt")})
        elif path.name == "box_track_labels_trainval.zip":
            selected.update({f.name: f for f in (base / "bdd100k/labels/box_track_20").glob("*/*.json")})
            with path.open("rb") as file:
                row["current_md5"] = hashlib.file_digest(file, "md5").hexdigest()
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                row["entries"] += 1
                if member.is_dir():
                    continue
                name = PurePosixPath(member.filename).name
                row["jpg_entries"] += name.lower().endswith(".jpg")
                row["gt_entries"] += name.lower().endswith((".txt", ".json"))
                row["zero_byte_file_entries"] += member.file_size == 0
                local = selected.pop(name, None)
                if local is None:
                    continue
                rel = local.relative_to(PROJECT).as_posix()
                match = local.stat().st_size == member.file_size and crc32(local) == member.CRC
                if not match:
                    row["content_differences"].append(rel)
                else:
                    row["matched_content"] += 1
                if name.lower().endswith(".jpg") or len(row["check_examples"]) < 2:
                    row["check_examples"].append({"local": rel, "member": member.filename,
                                                  "zip_crc32": f"{member.CRC:08x}", "match": match})
        row["extra_local_gt"] = sorted(local.relative_to(PROJECT).as_posix() for local in selected.values())
        print(path.name, row["entries"], row["matched_content"], flush=True)
    (STATS / "archive_provenance.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
