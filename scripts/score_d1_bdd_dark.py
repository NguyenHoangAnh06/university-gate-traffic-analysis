"""Evaluate the frozen D1 crop rule on external BDD night images."""
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch

import pilot_d1_far_crops as pilot
from predict_frozen_campusflow import SCORE_FLOOR
from score_bdd_small_recall import FOCUS, lighting_curves, matched_precision

DEV = Path(os.environ["LOCALAPPDATA"])/"CampusFlowMOT/bdd100k/additional_dark_val_512"
ROOT = pilot.OUT/"d1_bdd_dark_external"


def stream(model, files, selected, tiled, on_batch=None, *, capture_before_merge=False, full_imgsz=960,
           extra_band=False, max_crop_area=96**2, gamma=1.0, filter_crop_edges=True,
           horizontal_overlap=.25, clahe=False, capture_filter_audit=False, half=False,
           crop_window=None, timings=None):
    options = dict(imgsz=960,device=0,conf=SCORE_FLOOR,iou=.70,
                   max_det=300,verbose=False,classes=sorted(selected),half=half)
    mapping = {cid:pilot.CLASSES[name] for cid,name in selected.items()}
    inverse = {cid:index for index,cid in mapping.items()}
    tile_options = dict(options,classes=sorted(cid for cid,name in selected.items() if name in FOCUS))
    lut = None if gamma == 1 else pilot.np.rint(
        255 * (pilot.np.arange(256) / 255) ** gamma).astype("uint8")
    contrast = pilot.cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)) if clahe else None
    for i in range(0,len(files),pilot.BATCH):
        started = time.perf_counter()
        batch = files[i:i+pilot.BATCH]
        images = [pilot.cv2.imdecode(pilot.np.fromfile(path,dtype="uint8"),pilot.cv2.IMREAD_COLOR)
                  for path in batch]
        if any(image is None for image in images):
            raise ValueError(f"Cannot decode BDD sample {batch}")
        if lut is not None:
            images = [pilot.cv2.LUT(image, lut) for image in images]
        if contrast is not None:
            for index, image in enumerate(images):
                lab = pilot.cv2.cvtColor(image, pilot.cv2.COLOR_BGR2LAB)
                lab[:, :, 0] = contrast.apply(lab[:, :, 0])
                images[index] = pilot.cv2.cvtColor(lab, pilot.cv2.COLOR_LAB2BGR)
        if timings is not None:
            timings["decode_preprocess"] += time.perf_counter() - started
            started = time.perf_counter()
        full = model.predict(images, **dict(options, imgsz=full_imgsz))
        if timings is not None:
            timings["full_model"] += time.perf_counter() - started
            started = time.perf_counter()
        bands = ((.25, .63), (.48, .86)) if extra_band else ((.25, .63),)
        horizontal_span = (0., 1.)
        if crop_window is not None:
            left, top, right, bottom = crop_window
            bands = ((top, bottom),)
            horizontal_span = (left, right)
        tiles_per_frame = 3 * len(bands)
        tiles = [tile for image in images for band in bands
                 for tile in pilot.crops(image, band, horizontal_overlap, horizontal_span)] if tiled else []
        if timings is not None:
            timings["crop_preparation"] += time.perf_counter() - started
            started = time.perf_counter()
        crops = []
        for offset in range(0, len(tiles), 3 * pilot.BATCH):
            crops.extend(model.predict([tile[-1] for tile in tiles[offset:offset+3*pilot.BATCH]],
                                       **tile_options))
        if timings is not None:
            timings["crop_model"] += time.perf_counter() - started
        for j,(path,result) in enumerate(zip(batch,full,strict=True)):
            started = time.perf_counter()
            if not tiled:
                result.path = path
                yield result
                continue
            base = [dict(xyxy=[x,y,u,v],conf=confidence,class_id=mapping[int(cid)])
                    for x,y,u,v,confidence,cid in result.boxes.data.cpu().tolist()]
            anchors = [d for d in base if d["conf"] >= .25]
            span = slice(j * tiles_per_frame, (j + 1) * tiles_per_frame)
            raw_crop = [] if capture_before_merge else None
            crop_audit = [] if capture_filter_audit else None
            proposed = pilot.additions(crops[span],tiles[span],mapping,[],anchors,
                                       before_merge=raw_crop, max_crop_area=max_crop_area,
                                       filter_crop_edges=filter_crop_edges, crop_audit=crop_audit)
            kept = [d for d in proposed if d["conf"] >= .25]
            stable = base+kept
            low = [d for d in proposed if d["conf"] < .25 and not any(
                d["class_id"] == a["class_id"] and d["conf"] <= a["conf"]
                and pilot.intersect_over_union(d["xyxy"],a["xyxy"]) >= .45 for a in stable
            )]
            rows = [d["xyxy"]+[d["conf"],inverse[d["class_id"]]] for d in stable+low]
            frame = SimpleNamespace(path=path,orig_shape=result.orig_shape,
                                  boxes=SimpleNamespace(data=torch.tensor(rows).reshape(-1,6)),
                                  before_merge=base+raw_crop if capture_before_merge else None,
                                  filter_audit=dict(full_count=len(base), max_det=options["max_det"],
                                                    tile_counts=[len(item.boxes) for item in crops[span]],
                                                    crop_candidates=crop_audit) if capture_filter_audit else None)
            if timings is not None:
                timings["merge_and_package"] += time.perf_counter() - started
            yield frame
        if (i+len(batch)) % 40 == 0 or i+len(batch) == len(files):
            if on_batch is not None:
                on_batch(i+len(batch))
            else:
                offset = len(files) if tiled else 0
                pilot.progress(f"Đang chấm BDD tối · {'D1' if tiled else 'A0'}",offset+i+len(batch))


def main():
    pilot.ROOT = ROOT
    pilot.TOTAL = len((DEV/"val_dark.txt").read_text().splitlines())*2
    pilot.progress("Đang nạp YOLO26m",0)
    cfg = json.loads((pilot.OUT/"campusflow_final_predictions/a0_960_exploratory/frozen_config.json").read_text())
    checkpoint = pilot.PROJECT/cfg["weights"]
    if pilot.sha256(checkpoint) != cfg["weights_sha256"]:
        raise ValueError("A0 checkpoint hash mismatch")
    model = pilot.YOLO(str(checkpoint))
    control = lighting_curves(model,DEV,"dark",960,
                              prediction_stream=lambda files,selected:stream(model,files,selected,False))
    candidate = lighting_curves(model,DEV,"dark",960,
                                prediction_stream=lambda files,selected:stream(model,files,selected,True))
    comparisons = {label:matched_precision(control[label],candidate[label]) for label in FOCUS}
    for label in FOCUS:
        comparisons[label]["d1_fixed_025"] = next(row for row in candidate[label] if row["conf"] == .25)
    report = dict(scope="External BDD night, moving-camera domain; do not deploy thresholds from this probe.",
                  samples=pilot.TOTAL//2,checkpoint_sha256=cfg["weights_sha256"],comparison=comparisons)
    (ROOT/"matched_precision.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    pilot.progress("Đã xuất matched_precision.json",pilot.TOTAL,"Hoàn tất")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pilot.progress("Xem stderr.log",pilot.DONE,"Dừng do lỗi")
        raise
