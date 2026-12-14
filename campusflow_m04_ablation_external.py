"""Check frozen operating points on labeled VisDrone validation and held-out test-dev."""
from argparse import ArgumentParser
import itertools

import numpy as np
import torch

from campusflow_m04_ablation import (
    AREA_RANGES, BASE_NMS, BASE_SCORE, CLASSES, MAX_DETECTIONS, OUT, load_checkpoint,
    match_image, read_json, run_batches, save_json, write_csv,
)
from campusflow_m04_ablation_report import metrics
from detection_data.dataset import DetectionDataset, manifest_rows
from p05.evaluation import IOU_THRESHOLDS, image_record, interpolated_ap
from p05.pipeline import ignore_boxes


def frozen_points(analysis):
    if analysis["H2"] is None:
        raise ValueError("Complete the CampusFlow NMS sweep before freezing configurations.")
    points = {(BASE_SCORE,BASE_NMS):["baseline"]}
    for name, row in analysis["selected"].items():
        points.setdefault((row["confidence"],row["nms_iou"]), []).append(name)
    return points


def dataset_exposure():
    train = {row["sha256"] for source in ("bdd100k","visdrone2019") for row in manifest_rows(source,"train")
             if row["included_in_split"]}
    val = {row["sha256"] for source in ("bdd100k","visdrone2019") for row in manifest_rows(source,"val")
           if row["included_in_split"]}
    test = [row for row in manifest_rows("visdrone2019","test-dev") if row["included_in_split"]]
    hits = [row["image_id"] for row in test if row["sha256"] in train or row["sha256"] in val]
    return {"test_dev_images_in_prepared_split":len(test),"exact_train_or_val_duplicates_in_test_dev":hits,
            "check":"SHA-256 against both prepared sources, train and val"}


def score_external(model, split, points, excluded):
    dataset = DetectionDataset("visdrone2019",split,"fcos_resnet50_fpn")
    indices = [index for index,row in enumerate(dataset.rows) if row["image_id"] not in excluded]
    thresholds = sorted({nms for _,nms in points})
    nms_records = {nms:[] for nms in thresholds}
    for pos in range(0,len(indices),4):
        batch = [dataset[index] for index in indices[pos:pos+4]]
        images = [image.cuda() for image,_,_ in batch]
        result,_,_,_ = run_batches(model,images,thresholds)
        for (_,_,proposals),(_,target,meta) in zip(result,batch,strict=True):
            labels = target["labels"].numpy()
            for nms,(boxes,scores,classes) in proposals.items():
                pred = dict(boxes=boxes,scores=scores,labels=classes)
                nms_records[nms].append(image_record(pred,target["boxes"].numpy(),labels,
                                                     ignore_boxes(meta).numpy(),MAX_DETECTIONS))
        if (pos+len(batch))%200==0 or pos+len(batch)==len(indices):
            print(f"VisDrone {split}: {pos+len(batch)}/{len(indices)}",flush=True)
    rows=[]
    for nms, records in nms_records.items():
        score_keys = [score for score,nms_iou in points if nms_iou == nms]
        totals = {score:np.zeros((len(CLASSES),3),dtype=np.int64) for score in score_keys}
        ap = []
        for cls in range(len(CLASSES)):
            class_ap = []
            for iou_index,iou in enumerate(IOU_THRESHOLDS):
                frames = [match_image(record["classes"][cls],iou,AREA_RANGES[0]) for record in records]
                truth = sum(row[2] for row in frames)
                scores = np.concatenate([row[0] for row in frames])
                statuses = np.concatenate([row[1] for row in frames])
                class_ap.append(interpolated_ap(scores,statuses,truth))
                if iou_index==0:
                    for score in score_keys:
                        active=scores>=score
                        tp=int((active & (statuses==1)).sum())
                        fp=int((active & (statuses==0)).sum())
                        totals[score][cls] = [tp, fp, truth-tp]
            if class_ap[0] is not None:
                ap.append(class_ap)
        for score,counts in totals.items():
            rows.append(dict(dataset="VisDrone2019-DET",split=split,images=len(indices),confidence=score,nms_iou=nms,
                 evaluation_iou=.5,configuration="; ".join(points[(score,nms)]),
                 **metrics(counts),macro_f1=float(np.mean([metrics(row)["f1"] for row in counts])),
                 mAP50_95=float(np.mean(ap)),mAP50=float(np.mean(np.asarray(ap)[:,0]))))
    return rows


if __name__=="__main__":
    args=ArgumentParser()
    args.add_argument("--split", choices=["val","test-dev","both"], default="both")
    split=args.parse_args().split
    points=frozen_points(read_json(OUT/"analysis.json"))
    exposure=dataset_exposure()
    save_json(OUT/"external_validation_protocol.json",dict(
        exposure, scope="Full VisDrone frames using P04 class mapping and P05 evaluator's source Ignore regions.",
        notes="Validation was used for checkpoint selection. Test-dev is held out; exclude exact train/val duplicates if present. Cross-domain, not held-out CampusFlow.",
        frozen=[dict(confidence=k[0],nms_iou=k[1],selected_for=v) for k,v in points.items()]))
    model,_=load_checkpoint()
    for dataset_split in (["val","test-dev"] if split=="both" else [split]):
        output=OUT/f"external_visdrone_{dataset_split}.csv"
        if output.exists():
            continue
        excluded=set(exposure["exact_train_or_val_duplicates_in_test_dev"]) if dataset_split=="test-dev" else set()
        rows=score_external(model,dataset_split,points,excluded)
        write_csv(output,rows)
