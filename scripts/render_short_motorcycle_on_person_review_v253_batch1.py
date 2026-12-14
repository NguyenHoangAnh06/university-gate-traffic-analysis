"""Render high-risk short motorcycle boxes mostly contained inside person boxes.

This is a visual-review queue only. Containment is not enough to delete a rider
or a legitimate motorcycle detection.
"""
import importlib.util
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
LABELS = ROOT / "botsort_by_class_60_repaired_v253"
QUEUE = GAP / "short_motorcycle_on_person_review_queue_v253.json"
OUT = GAP / "motorcycle_on_person_review_v253_batch1"
SOURCE_FRAMES = OUT / "source_frames"
FOCUS = OUT / "focus_tracks"
MAX_CANDIDATES = 40
VERSION = 253

renderer_path = Path(__file__).with_name("render_short_track_noise_review_v253_batch1.py")
spec = importlib.util.spec_from_file_location("short_track_frame_renderer", renderer_path)
frame_renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frame_renderer)
frame_renderer.SOURCE = LABELS
frame_renderer.OUT = OUT
frame_renderer.SOURCE_FRAMES = SOURCE_FRAMES


def select_candidates(rows, reviewed):
    by_video = defaultdict(list)
    for row in rows:
        key = (row["video"], int(row["track_id"]))
        if key not in reviewed:
            by_video[row["video"]].append(row)
    for items in by_video.values():
        items.sort(key=lambda r: (-int(r["matching_frame_count"]), -int(r["length"]),
                                  float(r["person_box_matches"][0]["motorcycle_confidence"] or 1),
                                  int(r["track_id"])))
    selected = []
    cursor = 0
    videos = sorted(by_video)
    while len(selected) < MAX_CANDIDATES:
        added = False
        for video in videos:
            items = by_video[video]
            if cursor < len(items):
                selected.append(items[cursor])
                added = True
                if len(selected) == MAX_CANDIDATES:
                    break
        if not added:
            break
        cursor += 1
    return selected


def crop_panel(image, moto_box, person_boxes, title, subtitle, width=480, height=300):
    h, w = image.shape[:2]
    boxes = [moto_box, *person_boxes]
    x1 = max(0, int(min(b[0] for b in boxes)) - 110)
    y1 = max(0, int(min(b[1] for b in boxes)) - 90)
    x2 = min(w, int(max(b[2] for b in boxes)) + 110)
    y2 = min(h, int(max(b[3] for b in boxes)) + 90)
    crop = image[y1:y2, x1:x2].copy()
    for box in person_boxes:
        a, b, c, d = [int(round(v)) for v in box]
        cv2.rectangle(crop, (a-x1, b-y1), (c-x1, d-y1), (255, 190, 0), 2)
    a, b, c, d = [int(round(v)) for v in moto_box]
    cv2.rectangle(crop, (a-x1, b-y1), (c-x1, d-y1), (40, 255, 60), 3)
    scale = min((width-12)/max(crop.shape[1],1), (height-55)/max(crop.shape[0],1))
    crop = cv2.resize(crop, (max(1,int(crop.shape[1]*scale)), max(1,int(crop.shape[0]*scale))), interpolation=cv2.INTER_AREA)
    canvas = np.full((height,width,3), 28, dtype=np.uint8)
    cv2.putText(canvas,title[:65],(5,18),cv2.FONT_HERSHEY_SIMPLEX,0.43,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(canvas,subtitle[:65],(5,39),cv2.FONT_HERSHEY_SIMPLEX,0.40,(255,220,120),1,cv2.LINE_AA)
    ox=(width-crop.shape[1])//2; oy=50+(height-50-crop.shape[0])//2
    canvas[oy:oy+crop.shape[0],ox:ox+crop.shape[1]]=crop
    return canvas


def main():
    if OUT.exists():
        raise FileExistsError(f"Review folder already exists: {OUT}")
    integrity=json.loads((LABELS/"integrity_audit.json").read_text(encoding="utf-8"))
    if integrity.get("status")!="passed" or integrity.get("version")!=VERSION:
        raise AssertionError(f"V{VERSION} integrity must pass before rendering")
    queue=json.loads(QUEUE.read_text(encoding="utf-8"))
    if queue.get("version")!=VERSION:
        raise AssertionError(f"Expected V{VERSION} cross-class queue")
    reviewed=frame_renderer.collect_previously_reviewed()
    selected=select_candidates(queue["candidates"],reviewed)
    if not selected:
        raise RuntimeError("No unreviewed candidates remain")
    OUT.mkdir(parents=True)
    SOURCE_FRAMES.mkdir(); FOCUS.mkdir()
    frame_specs=[{"video":r["video"],"frames":r["frames"]} for r in selected]
    indices,frame_counts=frame_renderer.extract_frames(frame_specs,frame_renderer.load_manifest())
    cache={}
    pages=[]
    rendered=[]
    for rank,row in enumerate(selected,1):
        video=row["video"]; tid=int(row["track_id"])
        match_by_frame=defaultdict(list)
        for hit in row["person_box_matches"]:
            match_by_frame[int(hit["frame"])].append(hit["person_box"])
        panels=[]
        for frame in row["frames"]:
            frame=int(frame); path=SOURCE_FRAMES/f"{video}_f{frame:04d}.jpg"
            image=cache.setdefault((video,frame),cv2.imread(str(path)))
            if image is None:
                raise RuntimeError(f"Unable to read source frame {path}")
            lines=(LABELS/f"{video}.jsonl").open(encoding="utf-8")
            for _ in range(frame+1): line=next(lines)
            record=json.loads(line); lines.close()
            detections=[d for d in record["detections"] if d.get("track_id")==tid]
            if len(detections)!=1:
                raise AssertionError(f"Expected one motorcycle row {video} ID{tid} f{frame}")
            boxes=match_by_frame.get(frame,[])
            panel=crop_panel(image,detections[0]["xyxy"],boxes,
                f"#{rank} {video} motorcycle ID{tid} | f{frame}",
                f"track {row['length']} boxes; contained-by-person hits {row['matching_frame_count']}")
            panels.append(panel)
        cols=min(3,len(panels)); rows_n=math.ceil(len(panels)/cols)
        sheet=np.full((rows_n*300,cols*480,3),24,dtype=np.uint8)
        for i,panel in enumerate(panels):
            y=(i//cols)*300; x=(i%cols)*480; sheet[y:y+300,x:x+480]=panel
        filename=f"track_{rank:02d}_{video}_id{tid}.jpg"
        cv2.imwrite(str(FOCUS/filename),sheet,[cv2.IMWRITE_JPEG_QUALITY,93])
        pages.append(panels[0])
        item=dict(row); item.update({"review_index":rank,"evidence_images":[f"focus_tracks/{filename}"],"verdict":"PENDING_VISUAL_REVIEW"})
        rendered.append(item)
    for start in range(0,len(pages),12):
        chunk=pages[start:start+12]; rows=[]
        for i in range(0,len(chunk),3):
            group=chunk[i:i+3]
            while len(group)<3: group.append(np.full_like(pages[0],24))
            rows.append(np.hstack(group))
        cv2.imwrite(str(OUT/f"contact_page_{start//12+1:02d}.jpg"),np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,93])
    summary={"version":VERSION,"source_version":VERSION,"candidate_count":len(rendered),"queue_total":queue["candidate_track_count"],
        "previously_reviewed_track_ids_excluded":len(reviewed),"source_frames":sum(map(len,indices.values())),
        "videos":dict(Counter(x["video"] for x in rendered)),"rule":"Review-only geometric queue: each motorcycle box is at least 80% contained in a person box and <=65% its area; linked rider-role rows excluded. Containment alone is not grounds to delete."}
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (OUT/"review_candidates.json").write_text(json.dumps(rendered,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=="__main__": main()

