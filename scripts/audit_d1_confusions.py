"""Count class confusions in the locked A0 and D1 operating predictions."""
import csv
import json
from collections import Counter
from datetime import datetime, timedelta, timezone

import numpy as np

from analyze_yolo_errors import overlaps
from inventory_campusflow_test import DATA, OUT

ROOT = OUT/"d1_far_crop_all11/confusion_audit"
CLASSES = {"person","motorcycle","car","bus","truck"}


def confusion(refs, preds):
    preds = sorted(preds,key=lambda b:b["conf"],reverse=True)
    matrix = overlaps(refs,preds).T
    names = np.array([r["class"] for r in refs])
    claimed = np.zeros(len(refs),dtype=bool)
    misses = []
    for pred,ious in zip(preds,matrix,strict=True):
        indices = np.flatnonzero((ious>=.5) & ~claimed & (names==pred["class"]))
        if indices.size:
            claimed[indices[np.argmax(ious[indices])]] = True
        else:
            misses.append((pred["class"],ious))
    for label,ious in misses:
        indices = np.flatnonzero((ious>=.5) & ~claimed & (names!=label))
        if indices.size:
            index = indices[np.argmax(ious[indices])]
            claimed[index] = True
            yield str(names[index]),label


def main():
    lock = json.loads((OUT/"campusflow_test_lock.json").read_text())
    base = OUT/"campusflow_final_predictions/a0_960_exploratory"
    total = sum(v["frames"] for v in lock["videos"])
    counts = Counter()
    done = 0

    def progress(stage):
        now = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
        (ROOT/"AUDIT_PROGRESS.md").write_text(f"# D1 · Nhầm lớp ở confidence 0,25\n\n"
            f"{stage} · {done}/{total} frame · {now}\n\n[Log chạy](stdout.log) · [Log lỗi](stderr.log)\n",
            encoding="utf-8")

    try:
        progress("Đang rá soát")
        for v in lock["videos"]:
            vid = v["video"]
            count = 0
            with (DATA/"labels/roi"/f"{vid}.jsonl").open(encoding="utf-8") as refs, \
                    (base/f"{vid}.jsonl").open(encoding="utf-8") as a0, \
                    (ROOT.parent/f"{vid}.jsonl").open(encoding="utf-8") as added:
                for x,y,z in zip(refs,a0,added,strict=True):
                    reference,baseline,extra = map(json.loads,(x,y,z))
                    if len({r["frame_idx"] for r in (reference,baseline,extra)}) != 1 or baseline["video_id"] != vid:
                        raise ValueError(f"Frame alignment mismatch {vid}/{count}")
                    truth = [d for d in reference["detections"] if d["class"] in CLASSES]
                    old = baseline["operating_detections"]
                    for model,boxes in (("A0",old),("D1",old+extra["added"])):
                        counts.update((vid,v["lighting"],model,*pair) for pair in confusion(truth,boxes))
                    count += 1
                    done += 1
                    if count % 500 == 0:
                        progress(f"Đang rà soát {vid.upper()}")
            if count != v["frames"]:
                raise ValueError(f"Frame count mismatch for {vid}")
            print(vid,count,flush=True)
            progress(f"Đã xong {vid.upper()}")
        with (ROOT/"confusions.csv").open("w",encoding="utf-8-sig",newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("video","lighting","model","reference_class","predicted_class","count"))
            writer.writerows((*key,num) for key,num in sorted(counts.items()))
        progress("Hoàn tất")
    except Exception:
        progress("Dừng do lỗi")
        raise


if __name__ == "__main__":
    main()
