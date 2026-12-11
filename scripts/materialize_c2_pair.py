"""Materialize the equal-budget BDD C2 sampling rehearsal as YOLO datasets."""
import csv
import hashlib
import json
import os
import time
from datetime import datetime, timedelta, timezone

from prepare_c2_sampler import OUT, SOURCE

REPORT = OUT/"c2_sampler_bdd_dry_run"
DEST = SOURCE.with_name("c2_sampler_bdd_rehearsal")
CLASSES = ["person","motorcycle","car","bus","truck"]


def progress(stage, done, total):
    timestamp = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
    target = REPORT/"C2_PROGRESS.md"
    temp = target.with_suffix(".tmp")
    temp.write_text(f"# C2 · Chuẩn bị cặp dữ liệu BDD\n\n{stage} · {done}/{total} lượt ảnh · {timestamp}\n\n"
                    "[Log chạy](materialize_stdout.log) · [Log lỗi](materialize_stderr.log)\n",encoding="utf-8")
    for attempt in range(8):
        try:
            temp.replace(target)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.15)


def link_example(root, subset, name, stem):
    for kind,suffix in (("images",".jpg"),("labels",".txt")):
        source = SOURCE/kind/subset/f"{name}{suffix}"
        target = root/kind/subset/f"{stem}{suffix}"
        if target.exists():
            if not os.path.samefile(source,target):
                raise ValueError(f"Existing file is not the intended source: {target}")
        else:
            os.link(source,target)


def main():
    manifest = REPORT/"paired_train_manifest.csv"
    with manifest.open(encoding="utf-8",newline="") as stream:
        rows = list(csv.DictReader(stream))
    validation = sorted(p.stem for p in (SOURCE/"images/val").glob("*.jpg"))
    total = (len(rows)+len(validation))*2
    done = 0
    progress("Đang tạo tập train và dev",done,total)
    try:
        for role in ("control","treatment"):
            root = DEST/role
            for kind in ("images","labels"):
                for split in ("train","val"):
                    (root/kind/split).mkdir(parents=True,exist_ok=True)
            for split,examples in (
                ("train",((r[f"{role}_image"],f"{i:06d}_{r[f'{role}_image']}")
                          for i,r in enumerate(rows))),
                ("val",((name,name) for name in validation)),
            ):
                for name, stem in examples:
                    link_example(root,split,name,stem)
                    done += 1
                    if done % 100 == 0:
                        progress(f"Đang tạo {role} · {split}",done,total)
                expected = len(rows) if split == "train" else len(validation)
                images = {p.stem for p in (root/"images"/split).glob("*.jpg")}
                labels = {p.stem for p in (root/"labels"/split).glob("*.txt")}
                if images != labels or len(images) != expected:
                    raise ValueError(f"Unexpected sample count or missing labels for {role}/{split}")
            dataset = f"path: {json.dumps(root.as_posix())}\ntrain: images/train\nval: images/val\nnames: {json.dumps(CLASSES)}\n"
            (root/"dataset.yaml").write_text(dataset,encoding="utf-8")
        evidence = dict(scope="BDD sampler rehearsal, not selected C2 training data.",
                        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                        train_slots_per_branch=len(rows),validation_images_per_branch=len(validation),
                        changed_train_slots=sum(r["control_image"] != r["treatment_image"] for r in rows),
                        yaml={r:str(DEST/r/"dataset.yaml") for r in ("control","treatment")})
        (REPORT/"materialized.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")
        progress("Hoàn tất · xem materialized.json",done,total)
    except Exception:
        progress("Dừng do lỗi · xem materialize_stderr.log",done,total)
        raise


if __name__ == "__main__":
    main()
