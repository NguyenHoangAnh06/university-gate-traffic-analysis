"""Add low-score D1 proposals and score AP while preserving the audited operating point."""
import json
import traceback
from itertools import islice

import evaluate_yolo_default_families as benchmark
import pilot_d1_far_crops as pilot
from predict_frozen_campusflow import SCORE_FLOOR
from score_reviewed25_sparse import evaluate_class

ROOT = pilot.OUT / "d1_far_crop_all11" / "ranked"


def main():
    pilot.ROOT = ROOT
    lock = json.loads((pilot.OUT/"campusflow_test_lock.json").read_text())
    videos = lock["videos"]
    pilot.TOTAL = sum(v["frames"] for v in videos)
    pilot.progress("Đang nạp mô hình", 0)
    a0 = pilot.OUT/"campusflow_final_predictions/a0_960_exploratory"
    config = json.loads((a0/"frozen_config.json").read_text())
    checkpoint = pilot.PROJECT/config["weights"]
    if pilot.sha256(checkpoint) != config["weights_sha256"]:
        raise ValueError("A0 checkpoint hash mismatch")
    model = pilot.YOLO(str(checkpoint))
    mapping = pilot.resolve_model_ids(model)
    focus = {pilot.CLASSES[c] for c in pilot.FOCUS}
    focus_ids = [i for i,c in mapping.items() if c in focus]
    roi = json.loads((pilot.DATA/"roi_config.json").read_text(encoding="utf-8"))["videos"]
    done = 0
    for video in videos:
        name = video["video"]
        with (a0/f"{name}.jsonl").open(encoding="utf-8") as before, \
                (ROOT.parent/f"{name}.jsonl").open(encoding="utf-8") as d1, \
                (ROOT/f"{name}.jsonl").open("w", encoding="utf-8") as output:
            rows = zip(before,d1,strict=True)
            count = 0
            for batch in iter(lambda: list(islice(rows,pilot.BATCH)), []):
                samples = []
                for baseline_line,d1_line in batch:
                    baseline = json.loads(baseline_line)
                    stored = json.loads(d1_line)
                    frame = baseline["frame_idx"]
                    if stored["frame_idx"] != frame or baseline["video_id"] != name:
                        raise ValueError(f"Prediction alignment mismatch {name}/{frame}")
                    path = pilot.DATA/"frames"/name/f"{frame:06d}.jpg"
                    image = pilot.cv2.imdecode(pilot.np.fromfile(path,dtype="uint8"),pilot.cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError(f"Cannot decode {path}")
                    samples.append((baseline,stored,list(pilot.crops(image))))
                tiles = [tile for _,_,group in samples for tile in group]
                results = model.predict([tile[-1] for tile in tiles],classes=focus_ids,imgsz=960,
                                        device=0,conf=SCORE_FLOOR,iou=.7,max_det=300,verbose=False)
                for i,(baseline,stored,group) in enumerate(samples):
                    frame = stored["frame_idx"]
                    stable = baseline["detections"] + stored["added"]
                    anchors = [b for b in stable if b["conf"] >= .25]
                    proposals = pilot.additions(results[i*3:i*3+3],group,mapping,
                                                pilot.active_regions(roi[name],frame),anchors)
                    low = [b for b in proposals if b["conf"] < .25 and not any(
                        a["class_id"] == b["class_id"] and a["conf"] >= b["conf"]
                        and pilot.intersect_over_union(a["xyxy"],b["xyxy"]) >= .45
                        for a in stable
                    )]
                    output.write(json.dumps(dict(video_id=name,frame_idx=frame,detections=stable+low),
                                            separators=(",",":"))+"\n")
                done += len(samples)
                count += len(samples)
                if count % 40 == 0 or count == video["frames"]:
                    pilot.progress(f"Đang xuất dự đoán AP · {name.upper()} {count}/{video['frames']}",done)
            if count != video["frames"]:
                raise ValueError(f"Unexpected frame count for {name}: {count}")
    benchmark.DATASET = pilot.DATA
    benchmark.CLASSES = {cid:name for name,cid in pilot.CLASSES.items()}
    benchmark.evaluate_class = evaluate_class
    for group in ("all","day","dark"):
        pilot.progress(f"Đang chấm AP · {group}",done)
        subset = [v["video"] for v in videos if group == "all" or v["lighting"] == group]
        result = benchmark.evaluate_predictions("D1 ranked",ROOT,subset)
        (ROOT/f"ap_{group}.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    pilot.progress("Đã xuất AP theo sáng/tối và toàn bộ",done,"Hoàn tất")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        pilot.progress("Xem stderr.log",pilot.DONE,"Dừng do lỗi")
        raise SystemExit(1)
