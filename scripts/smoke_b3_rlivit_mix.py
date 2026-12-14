"""Exercise the B3 RGB/BDD data path and a single YOLO training epoch."""
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

from ultralytics import YOLO

from audit_b3_rgb_targeted import RangeArchive
from inventory_campusflow_test import OUT
from materialize_b3_rlivit_mix import NAMES, SOURCE, export_rgb, link
from predict_frozen_campusflow import sha256
from prepare_b3_rlivit_audit import BYTES, ROOT

SMOKE = ROOT/"smoke"


def status(stage):
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
    (SMOKE/"PROGRESS.md").write_text(
        f"# B3 · Smoke train\n\n{stage} · {now}\n\n[Log chạy](stdout.log) · [Log lỗi](stderr.log)\n",
        encoding="utf-8")


def main():
    status("Đang lấy hai ảnh RGB và nhãn từ vị trí train")
    try:
        rows = json.loads((ROOT/"targeted_audit/samples.json").read_text())
        selected = [next(r for r in rows if r["location"]==loc and r["lighting"]==light)
                    for loc,light in (("3","day"),("7","night"))]
        config = json.loads((OUT/"campusflow_final_predictions/a0_960_exploratory/frozen_config.json").read_text())
        weights = Path(config["weights"])
        if sha256(weights)!=config["weights_sha256"]:
            raise ValueError("A0 checkpoint hash mismatch")
        with tempfile.TemporaryDirectory(prefix="campusflow_b3_mix_") as directory:
            data = Path(directory)
            for split in ("train","val"):
                for kind in ("images","labels"):
                    (data/kind/split).mkdir(parents=True)
                image_root = SOURCE/"images"/split
                for path in sorted(image_root.glob("*.jpg"))[:2]:
                    link(path,data/"images"/split/path.name)
                    label = path.with_suffix(".txt").name
                    link(SOURCE/"labels"/split/label,data/"labels"/split/label)
            remote = RangeArchive()
            with ZipFile(remote) as bundle:
                members = [bundle.getinfo(row[k]) for row in selected for k in ("rgb","xml")]
                remote.cache = tuple((i.header_offset,remote.fetch(
                    i.header_offset,min(BYTES,i.header_offset+i.compress_size+1024))) for i in members)
                for row in selected:
                    export_rgb(bundle,row,data/"images/train",data/"labels/train")
            yaml = data/"dataset.yaml"
            yaml.write_text(f"path: {json.dumps(data.as_posix())}\ntrain: images/train\nval: images/val\n"
                            f"names: {json.dumps(NAMES)}\n",encoding="utf-8")
            status("Đang chạy GPU · 0/1 epoch")
            result = YOLO(str(weights)).train(data=str(yaml),imgsz=640,epochs=1,batch=2,device=0,
                                              workers=0,amp=True,optimizer="AdamW",lr0=.001,
                                              deterministic=True,seed=42,close_mosaic=0,
                                              project=str(SMOKE),name="fit",plots=False)
            report = dict(scope="Smoke only; no benchmark or threshold selection.",
                          train_images=4,val_images=2,rlivit_images=[r["rgb"] for r in selected],
                          metrics=result.results_dict,
                          weights_sha256=sha256(SMOKE/"fit/weights/best.pt"))
            (SMOKE/"result.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
            status("Hoàn tất · 1/1 epoch")
    except Exception:
        status("Dừng do lỗi")
        raise


if __name__ == "__main__":
    main()
