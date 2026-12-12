"""Render synchronized CampusFlow H1/H2 comparison from scored detections."""
import argparse
import itertools
from pathlib import Path
import subprocess
import zipfile

import cv2
import numpy as np

from campusflow_m04_ablation import ARCHIVE, BASE_NMS, BASE_SCORE, NMS, OUT, manifest_and_rois, read_json, rows_for_video, save_json, saved
from campusflow_m04_ablation_score import label_arrays, match_classes, overlaps_xyxy, pred_arrays

VIDEO = "huce_002"
LENGTH = 120
WIDTH, HEIGHT, FPS = 1920, 490, 10
PANEL_W, PANEL_H, PANEL_Y = 620, 348, 100
GREEN, RED, AMBER = (152,220,39), (100,105,255), (75,205,255)
WHITE, MUTED, BG = (248,245,236), (206,192,169), (37,27,18)
FACE = cv2.FONT_HERSHEY_SIMPLEX


def label(image,text,xy,scale=.58,color=WHITE,thickness=1):
    cv2.putText(image,text,xy,FACE,scale,color,thickness,cv2.LINE_AA)


def box_coordinates(box):
    points = (box*np.array([PANEL_W/1920,PANEL_H/1080]*2)).round().astype(int)
    return (int(np.clip(points[0],0,PANEL_W-1)),int(np.clip(points[1],0,PANEL_H-1)),
            int(np.clip(points[2],0,PANEL_W-1)),int(np.clip(points[3],0,PANEL_H-1)))


def dashed_box(image, raw):
    a,b,c,d=box_coordinates(raw)
    for x in range(a,c,8):
        cv2.line(image,(x,b),(min(x+4,c),b),AMBER,1)
        cv2.line(image,(x,d),(min(x+4,c),d),AMBER,1)
    for y in range(b,d,8):
        cv2.line(image,(a,y),(a,min(y+4,d)),AMBER,1)
        cv2.line(image,(c,y),(c,min(y+4,d)),AMBER,1)


def overlay(image, boxes, classes, truth, gt_classes):
    overlaps=overlaps_xyxy(boxes,truth)
    assignment=match_classes(overlaps,classes,gt_classes,np.array([0.5]))[0]
    hit=assignment>=0
    uncovered=np.ones(len(truth),dtype=bool)
    uncovered[assignment[hit]]=False
    for box,trial in zip(boxes,hit,strict=True):
        a,b,c,d=box_coordinates(box)
        cv2.rectangle(image,(a,b),(c,d),GREEN if trial else RED,1)
    for box in truth[uncovered]:
        dashed_box(image,box)
    return np.array([hit.sum(),(~hit).sum(),uncovered.sum()],dtype=np.int64)


def create(ffmpeg):
    cv2.setNumThreads(2)
    analysis=read_json(OUT/"analysis.json")
    if not analysis["H2"]:
        raise ValueError("Finish scoring H2 before rendering the comparison.")
    h1=max([r for r in analysis["H1"] if not r["is_original"]],key=lambda r:r["f1"])
    h2=max([r for r in analysis["H2"] if not r["is_original"]],key=lambda r:r["f1"])
    options=[("Baseline",BASE_SCORE,BASE_NMS),("H1 | Confidence",h1["confidence"],BASE_NMS),
             ("H2 | NMS",BASE_SCORE,h2["nms_iou"])]
    videos=OUT/"videos"
    videos.mkdir(exist_ok=True)
    target=videos/"huce_002_baseline_h1_h2_h264.mp4"
    partial=target.with_suffix(".part.mp4")
    cmd=[str(ffmpeg),"-hide_banner","-loglevel","error","-y","-f","rawvideo","-pixel_format","bgr24",
         "-video_size",f"{WIDTH}x{HEIGHT}","-framerate",str(FPS),"-i","pipe:0",
         "-an","-c:v","libx264","-preset","fast","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(partial)]
    with np.load(OUT/"nms_cache"/f"{VIDEO}.npz") as data:
        offsets, nms_boxes, nms_scores, nms_classes=[data[name] for name in ("offsets","boxes","scores","classes")]
    totals=np.zeros((3,3),dtype=np.int64)
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder, zipfile.ZipFile(ARCHIVE) as archive:
        _,rois=manifest_and_rois(archive)
        for frame,(baseline,gt_row) in enumerate(itertools.islice(rows_for_video(archive,VIDEO),LENGTH)):
            raw=archive.read(f"final_v268/frames/{VIDEO}/{frame:06d}.jpg")
            image=cv2.resize(cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR),(PANEL_W,PANEL_H),interpolation=cv2.INTER_AREA)
            roi=rois[VIDEO](frame)
            gt,gt_classes,_=label_arrays(gt_row)
            board=np.full((HEIGHT,WIDTH,3),BG,dtype=np.uint8)
            label(board,"M04 FCOS  |  CampusFlow V268  |  huce_002",(15,32),.84,WHITE,2)
            label(board,f"Frame {frame:06d}   |   {frame/FPS:04.1f}s   |   Evaluation IoU 0.50",(1370,31),.58,MUTED)
            for slot,(name,confidence,nms) in enumerate(options):
                x=15+635*slot
                panel=image.copy()
                if nms==BASE_NMS:
                    boxes,scores,classes,_=pred_arrays(baseline,roi)
                else:
                    offset=frame*len(NMS)+NMS.index(nms)
                    a,b=offsets[offset:offset+2]
                    boxes=nms_boxes[a:b].astype(np.float64)
                    scores=nms_scores[a:b].astype(np.float64)
                    classes=nms_classes[a:b]
                    inside=np.flatnonzero(saved.in_roi(boxes,roi))
                    selected=inside[np.argsort(-scores[inside],kind="stable")]
                    boxes,scores,classes=boxes[selected],scores[selected],classes[selected]
                active=scores>=confidence
                counts=overlay(panel,boxes[active],classes[active],gt,gt_classes)
                totals[slot]+=counts
                board[PANEL_Y:PANEL_Y+PANEL_H,x:x+PANEL_W]=panel
                label(board,f"{name}    score {confidence:.2f}    NMS {nms:.2f}",(x,66),.63,WHITE,2)
                label(board,f"TP {counts[0]}     FP {counts[1]}     FN {counts[2]}",(x,89),.54,MUTED)
            for x,color,name in [(15,GREEN,"TP"),(105,RED,"FP"),(195,AMBER,"FN (dashed)")]:
                cv2.rectangle(board,(x,463),(x+11,474),color,-1)
                label(board,name,(x+17,474),.51,MUTED)
            label(board,"Draft reference labels  |  Match by class in ROI  |  Five scored classes",(430,474),.51,MUTED)
            if frame==50:
                cv2.imwrite(str(videos/"huce_002_comparison_preview.jpg"),board)
            encoder.stdin.write(board.tobytes())
        encoder.stdin.close()
        if encoder.wait()!=0:
            raise RuntimeError("FFmpeg did not finish the comparison")
    probe=cv2.VideoCapture(str(partial))
    assert probe.isOpened() and probe.get(cv2.CAP_PROP_FRAME_COUNT)==LENGTH and probe.get(cv2.CAP_PROP_FPS)==FPS
    assert probe.read()[0]
    probe.set(cv2.CAP_PROP_POS_FRAMES,LENGTH-1)
    assert probe.read()[0]
    probe.release()
    partial.replace(target)
    save_json(videos/"huce_002_comparison_counts.json",
              [dict(configuration=name,confidence=conf,nms_iou=nms,frames=LENGTH,
                    **dict(zip(("TP","FP","FN"),map(int,row)))) for (name,conf,nms),row in zip(options,totals,strict=True)])
    print(target,totals.tolist(),flush=True)


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--ffmpeg",type=Path,required=True)
    create(args.parse_args().ffmpeg)
