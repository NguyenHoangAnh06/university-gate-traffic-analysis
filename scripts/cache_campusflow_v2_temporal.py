"""Cache pre-merge detections on the same contiguous public 10 FPS frames."""
import json
import os
from pathlib import Path

from audit_campusflow_v2_baseline import CLASSES, OUTPUT, ROOT, progress, suppress_by_class
from predict_frozen_campusflow import sha256
from probe_campusflow_v2_temporal import CACHES
from score_d1_bdd_dark import pilot, stream

CLASSES_BY_ID = {v:k for k,v in CLASSES.items()}


def main():
    model_path = ROOT.parents[3] / "yolo26x.pt"
    config = json.loads((ROOT / "campusflow_next/source_transfer/run/frozen_config.json").read_text())
    if sha256(model_path) != config["weights_sha256"]:
        raise ValueError("Checkpoint differs from the frozen run")
    local = Path(os.environ["LOCALAPPDATA"]) / "CampusFlowMOT"
    model = pilot.YOLO(str(model_path))
    pilot.BATCH = 4
    done = 0
    try:
        for folder, label in CACHES.items():
            cache = ROOT / "next_e1" / folder / "predictions.jsonl"
            frames = [json.loads(line) for line in cache.read_text(encoding="utf8").splitlines()]
            files = []
            for frame in frames:
                sequence, index = frame["frame"].rsplit("_", 1)
                file = (local / "helmet_dataset/yangon_sample" / sequence / f"{int(index):03d}.jpg"
                        if label == "motorcycle" else
                        local / "vietnam_tracking_public/frames_10fps" / f"vn_{int(index):06d}.png")
                files.append(str(file.resolve(strict=True)))
            wanted = {"motorcycle"} if label == "motorcycle" else {"car", "motorcycle", "bus", "truck"}
            selected = {i: name for i,name in model.names.items() if name in wanted}
            results = stream(model, files, selected, True, on_batch=lambda _: None,
                             full_imgsz=1536, capture_before_merge=True)
            with (OUTPUT / f"{folder}_premerge.jsonl").open("w", encoding="utf8") as out:
                for frame, file, result in zip(frames, files, results, strict=True):
                    if file != result.path:
                        raise ValueError(f"Unexpected frame path: {result.path}")
                    raw = result.before_merge
                    # Use the same detector/class ordering as the regular final NMS.
                    candidates = []
                    for x,y,u,v,conf,cid in result.boxes.data.tolist():
                        name = selected[int(cid)]
                        source_key = (CLASSES[name], tuple([x,y,u,v,conf]))
                        candidates.append((source_key, dict(label=label, xyxy=[x,y,u,v], conf=conf,
                                                           **{"class":name})))
                    from audit_campusflow_v2_baseline import box_key
                    from probe_d1_source_calibration import box_key as normalized_key
                    origins = {}
                    for b in raw:
                        origins.setdefault(box_key(b,b["class_id"]), "crop" if "class" in b else "full")
                    baseline = suppress_by_class([
                        b for (cid,_),b in candidates
                        if b["conf"] >= (.10 if origins[normalized_key(b,cid)] == "full" else .50)
                    ], .55)
                    raw_pool = [
                        dict(label=label, xyxy=b["xyxy"], conf=b["conf"],
                             source="crop" if "class" in b else "full")
                        for b in raw if b["conf"] >= .03
                    ]
                    record = dict(frame=frame["frame"], group=frame["group"], truth=frame["truth"],
                                  predictions=baseline, raw=raw_pool)
                    out.write(json.dumps(record) + "\n")
                    done += 1
                    if done % 20 == 0:
                        progress("Caching pre-merge 10 FPS external candidates", done, 467, "premerge.")
        if done != 467:
            raise ValueError(f"Incomplete temporal cache: {done}")
        progress("Complete pre-merge temporal cache", done, 467, "premerge.")
    except Exception:
        progress("Pre-merge temporal cache failed", done, 467, "premerge.")
        raise


if __name__ == "__main__":
    main()
