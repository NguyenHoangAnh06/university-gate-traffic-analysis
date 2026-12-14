"""Test YOLOE as a supplemental detector on the frozen external frames."""
import json
import time
from collections import Counter, defaultdict

from ultralytics import YOLOE

from audit_campusflow_v2_baseline import OUTPUT, ROOT, progress
from audit_campusflow_v2_small_tile_recall import external_frames
from predict_frozen_campusflow import sha256
from probe_campusflow_v2_small_tiles import score, sources
from score_frozen_campusflow import row_from_counts


def main():
    start = time.perf_counter()
    done = 0
    counts = defaultdict(Counter)
    try:
        checkpoint = ROOT.parents[3] / "yoloe-26x-seg.pt"
        model = YOLOE(str(checkpoint))
        model.set_classes(["person", "motorcycle"])
        first, other, dark = sources()
        with (OUTPUT / "dev_yoloe_candidates.jsonl").open("w", encoding="utf8") as cache:
            for camera, sample in external_frames():
                frame = sample["frame"]
                image = (first[frame] if camera == "location_1" else dark[frame]
                         if camera == "bdd_dark" else other[camera, frame])
                result = model.predict(image, imgsz=1280, conf=.08, device=0, half=True,
                                       max_det=300, verbose=False)[0]
                boxes = [
                    dict(xyxy=[x,y,u,v], conf=conf, **{"class":result.names[int(cid)]})
                    for x,y,u,v,conf,cid in result.boxes.data.cpu().tolist()
                ]
                score(sample, boxes, camera, counts)
                cache.write(json.dumps(dict(camera=camera, frame=frame, detections=boxes)) + "\n")
                done += 1
                if done % 40 == 0:
                    cache.flush()
                    progress("Running YOLOE detector comparison", done, 1448, "yoloe.")
        if done != 1448:
            raise ValueError(f"Unexpected dev frame count {done}")
        rows = [dict(row_from_counts(g,label,c), variant=v) for (g,v,label),c in sorted(counts.items())]
        report = dict(frames=done, seconds=time.perf_counter()-start, checkpoint_sha256=sha256(checkpoint), rows=rows)
        (OUTPUT / "dev_yoloe_scores.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        progress("Complete YOLOE detector comparison", done, 1448, "yoloe.")
    except Exception:
        progress("YOLOE detector comparison failed", done, 1448, "yoloe.")
        raise


if __name__ == "__main__":
    main()
