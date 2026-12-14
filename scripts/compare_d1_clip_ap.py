"""Compare A0 and D1 AP for completed ranked clips."""
import argparse
import json
from datetime import datetime, timedelta, timezone

import evaluate_yolo_default_families as benchmark
from inventory_campusflow_test import DATA, OUT
from predict_frozen_campusflow import CLASSES
from score_reviewed25_sparse import evaluate_class


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos",nargs="+")
    parser.add_argument("--tag")
    args = parser.parse_args()
    ranked = OUT/"d1_far_crop_all11/ranked"
    audit = json.loads((ranked/"operating_point_audit.json").read_text())
    if len(set(args.videos)) != len(args.videos) or any(v not in audit for v in args.videos):
        parser.error("Expected distinct clips with verified operating-point output")
    tag = args.tag or "_".join(args.videos)
    if not tag or not tag.replace("_","").isalnum():
        parser.error("Tag may contain letters, digits and underscores")
    benchmark.DATASET = DATA
    benchmark.CLASSES = {cid:name for name,cid in CLASSES.items()}
    benchmark.evaluate_class = evaluate_class
    root = ranked/f"ap_preview_{tag}"
    root.mkdir(exist_ok=True)

    def status(message, done):
        now = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
        file = root/"AP_PROGRESS.md"
        tmp = file.with_suffix(".tmp")
        tmp.write_text(f"# AP · {tag.upper()}\n\n{message} · {done}/2 model · {now}\n\n"
                       "[Log chạy](stdout.log) · [Log lỗi](stderr.log)\n",encoding="utf-8")
        tmp.replace(file)
        print(message,flush=True)

    paths = {"A0":OUT/"campusflow_final_predictions/a0_960_exploratory","D1":ranked}
    done = 0
    try:
        for name, path in paths.items():
            status(f"Đang chấm {name}",done)
            result = benchmark.evaluate_predictions(name,path,args.videos)
            (root/f"{name}.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
            done += 1
        status("Hoàn tất",done)
    except Exception:
        status("Dừng do lỗi",done)
        raise


if __name__ == "__main__":
    main()
