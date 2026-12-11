"""Audit high-coverage alternate IDs inside same-ID gaps in V99.

Evidence and contact sheets only. This script never edits tracked labels.
"""
import csv
import json
import math
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
REVIEW = ROOT / "gap_redetection_review"
INPUT = REVIEW / "long_gap_reacquisition_all_classes_v99.json"
LABELS = ROOT / "botsort_by_class_60_repaired_v99"
OUT_DIR = REVIEW / "high_coverage_reacquisition_v99"
OUT_JSON = OUT_DIR / "summary.json"
FPS = 10
MIN_COVERAGE = 0.90


def manifest_rows():
    with (PROJECT / "data" / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        return {row["video_id"]: row for row in csv.DictReader(f)}


def box_center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def box_wh(box):
    return (max(0.0, box[2] - box[0]), max(0.0, box[3] - box[1]))


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aw, ah = box_wh(a); bw, bh = box_wh(b)
    return inter / max(aw * ah + bw * bh - inter, 1e-9)


def shape_similarity(a, b):
    aw, ah = box_wh(a); bw, bh = box_wh(b)
    if min(aw, ah, bw, bh) <= 0:
        return 0.0
    return (min(aw / bw, bw / aw) + min(ah / bh, bh / ah)) / 2


def center_distance_over_diag(a, b):
    ac, bc = box_center(a), box_center(b)
    diag_a = math.hypot(*box_wh(a))
    diag_b = math.hypot(*box_wh(b))
    return math.hypot(ac[0] - bc[0], ac[1] - bc[1]) / max(1.0, (diag_a + diag_b) / 2)


def frame_expression(indexes):
    terms = [f"eq(n,{i})" for i in indexes]
    while len(terms) > 1:
        terms = [f"max({a},{b})" for a, b in zip(terms[::2], terms[1::2])] + (terms[-1:] if len(terms) % 2 else [])
    return terms[0]


def extract_frames(clip, indexes, folder):
    source = PROJECT.parent / clip["source_path"]
    wanted=set(indexes); source_indexes={}
    with (LABELS / f"{clip['video_id']}.jsonl").open(encoding="utf-8") as stream:
        for fi,line in enumerate(stream):
            if fi in wanted:
                rec=json.loads(line)
                source_indexes[fi]=int(float(rec["source_frame_idx"]))
                if len(source_indexes)==len(wanted): break
    if len(source_indexes)!=len(wanted):
        raise RuntimeError(f"Missing source-frame mapping for {clip['video_id']} {wanted-set(source_indexes)}")
    capture=cv2.VideoCapture(str(source))
    if not capture.isOpened(): raise RuntimeError(f"Cannot open source video {source}")
    result={}
    for frame in indexes:
        capture.set(cv2.CAP_PROP_POS_FRAMES,source_indexes[frame])
        ok,image=capture.read()
        if not ok or image is None: raise RuntimeError(f"Cannot decode {clip['video_id']} canonical frame {frame}")
        result[frame]=image
    capture.release()
    return result


def hist_descriptor(image, box):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    bw, bh = x2 - x1, y2 - y1
    xa, ya = max(0, int(x1 + .08 * bw)), max(0, int(y1 + .08 * bh))
    xb, yb = min(w, int(x2 - .08 * bw)), min(h, int(y2 - .08 * bh))
    crop = image[ya:yb, xa:xb]
    if crop.size == 0:
        return None, {"width": round(bw, 1), "height": round(bh, 1), "pixels": 0, "quality": "unavailable"}
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hs = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).astype(np.float32).ravel()
    vv = cv2.calcHist([hsv], [2], None, [8], [0, 256]).astype(np.float32).ravel()
    hs /= max(float(hs.sum()), 1e-9); vv /= max(float(vv.sum()), 1e-9)
    desc = np.concatenate([math.sqrt(.65) * np.sqrt(hs), math.sqrt(.35) * np.sqrt(vv)])
    pixels = int(crop.shape[0] * crop.shape[1])
    quality = "usable" if bw >= 20 and bh >= 24 and pixels >= 500 else "low_resolution"
    return desc, {"width": round(bw, 1), "height": round(bh, 1), "pixels": pixels, "quality": quality}


def appearance_similarity(a, b):
    return None if a is None or b is None else float(np.clip(np.dot(a, b), 0.0, 1.0))


def crop_tile(image, box, text, color, size=(280, 190)):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    pad = max(45, int(max(x2-x1, y2-y1) * .8))
    xa, ya = max(0, int(x1)-pad), max(0, int(y1)-pad)
    xb, yb = min(w, int(x2)+pad), min(h, int(y2)+pad)
    tile = image[ya:yb, xa:xb].copy()
    if tile.size == 0:
        tile = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    else:
        cv2.rectangle(tile, (max(0, int(x1)-xa), max(0, int(y1)-ya)),
                      (min(xb-xa-1, int(x2)-xa), min(yb-ya-1, int(y2)-ya)), color, 2)
        tile = cv2.resize(tile, size, interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile, (0, 0), (size[0]-1, 24), (20, 22, 28), -1)
    cv2.putText(tile, text[:48], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, .39, (255,255,255), 1, cv2.LINE_AA)
    return tile


def annotated_context(image, rows, frame, title, size=(280, 190)):
    # Crop around the nearest relevant object while preserving both boxes when present.
    present = [r for r in rows if r]
    if not present:
        tile = cv2.resize(image, size)
    else:
        boxes = [r["xyxy"] for r in present]
        xs = [b[0] for b in boxes] + [b[2] for b in boxes]
        ys = [b[1] for b in boxes] + [b[3] for b in boxes]
        pad = max(45, int(max(max(xs)-min(xs), max(ys)-min(ys))*.35))
        h,w=image.shape[:2]; xa=max(0,int(min(xs))-pad); ya=max(0,int(min(ys))-pad)
        xb=min(w,int(max(xs))+pad); yb=min(h,int(max(ys))+pad)
        tile=image[ya:yb,xa:xb].copy()
        for r in present:
            x1,y1,x2,y2=map(int,r["xyxy"])
            color=(45,225,45) if r.get("role")=="old" else (0,165,255)
            cv2.rectangle(tile,(max(0,x1-xa),max(0,y1-ya)),(min(xb-xa-1,x2-xa),min(yb-ya-1,y2-ya)),color,2)
        tile=cv2.resize(tile,size,interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile,(0,0),(size[0]-1,24),(20,22,28),-1)
    cv2.putText(tile,title[:48],(4,17),cv2.FONT_HERSHEY_SIMPLEX,.39,(255,255,255),1,cv2.LINE_AA)
    return tile


def render_contact(rows, manifests, frame_rows_by_video):
    all_sheets=[]
    for video in sorted({r["video"] for r in rows}):
        items=[r for r in rows if r["video"]==video]
        indexes=sorted({f for r in items for f in r["view_frames"]})
        with tempfile.TemporaryDirectory() as temp:
            images=extract_frames(manifests[video],indexes,Path(temp))
            for start in range(0,len(items),5):
                tiles=[]
                for r in items[start:start+5]:
                    item_tiles=[]
                    for f in r["view_frames"]:
                        rec=frame_rows_by_video[video].get(f,{})
                        olds=rec.get(r["old_id"],[]); alts=rec.get(r["alternate_id"],[])
                        boxes=[]
                        for row in olds:
                            row=dict(row); row["role"]="old"; boxes.append(row)
                        for row in alts:
                            row=dict(row); row["role"]="alt"; boxes.append(row)
                        who = "old" if olds and not alts else ("alt" if alts and not olds else "old+alt" if olds and alts else "gap")
                        item_tiles.append(annotated_context(images[f], boxes, f,
                            f'{video} #{r["rank"]} f{f} {who}'))
                    while len(item_tiles)<5: item_tiles.append(np.zeros((190,280,3),np.uint8))
                    strip=np.hstack(item_tiles)
                    header=(f'#{r["rank"]} {r["class"]} old {r["old_id"]} -> alt {r["alternate_id"]} '
                            f'gap {r["left_frame"]}-{r["right_frame"]} cov {r["coverage"]:.2f} '
                            f'offset {r["mean_center_offset"]:.2f} geom {r["endpoint_box_similarity"]:.2f} '
                            f'HSV {r["appearance_similarity"] if r["appearance_similarity"] is not None else -1:.2f} '
                            f'co {r["co_detection_frames"]}')
                    cv2.rectangle(strip,(0,0),(strip.shape[1]-1,27),(15,18,24),-1)
                    cv2.putText(strip,header[:150],(5,19),cv2.FONT_HERSHEY_SIMPLEX,.44,(255,255,255),1,cv2.LINE_AA)
                    tiles.append(strip)
                while len(tiles)<5: tiles.append(np.zeros((217,1400,3),np.uint8))
                sheet=np.vstack(tiles)
                target=OUT_DIR/f"top30_{video}_{start//5+1:02d}.jpg"
                cv2.imwrite(str(target),sheet)
                all_sheets.append(str(target.relative_to(ROOT)))
    return all_sheets


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report=json.loads(INPUT.read_text(encoding="utf-8"))
    manifests=manifest_rows()
    # Gather every candidate above the fixed 90% occupancy criterion.
    raw=[]; relevant=defaultdict(set)
    for video, data in report["videos"].items():
        for gap in data["same_id_long_gaps"]:
            missing=int(gap["missing_frames"])
            if missing <= 0: continue
            old=int(gap["track_id"]); left=int(gap["left_frame"]); right=int(gap["right_frame"])
            for alt in gap["same_class_alternative_ids_inside_bridge"]:
                alt_id=int(alt["track_id"]); hits=int(alt["hits"]); coverage=hits/missing
                if coverage+1e-9 < MIN_COVERAGE: continue
                row={"video":video,"class":gap["class"],"old_id":old,"alternate_id":alt_id,
                     "left_frame":left,"right_frame":right,"missing_frames":missing,"hits":hits,
                     "coverage":coverage,"gap_candidate":gap,"alt_candidate":alt}
                raw.append(row); relevant[video].update((old,alt_id))
    # Scan selected IDs over their entire lifetime, including same-frame co-detections.
    obs=defaultdict(lambda: defaultdict(list)); frame_rows_by_video={}
    for video, ids in relevant.items():
        frame_rows=defaultdict(lambda:defaultdict(list))
        with (LABELS/f"{video}.jsonl").open(encoding="utf-8") as stream:
            for fi,line in enumerate(stream):
                rec=json.loads(line)
                if int(rec.get("canonical_frame_index",-1))!=fi:
                    raise RuntimeError(f"frame order mismatch: {video}:{fi}")
                for det in rec.get("detections",[]):
                    tid=det.get("track_id")
                    if tid is None or int(tid) not in ids: continue
                    tid=int(tid); row=dict(det); row["xyxy"]=list(map(float,det["xyxy"]))
                    obs[video][tid].append((fi,row)); frame_rows[fi][tid].append(row)
        frame_rows_by_video[video]=frame_rows
        print("scanned",video,"candidate_ids",len(ids),flush=True)
    # Filter by endpoint presence and the requested full-lifetime/co-detection rule.
    eligible=[]
    for r in raw:
        video=r["video"]; old=r["old_id"]; alt=r["alternate_id"]; left=r["left_frame"]; right=r["right_frame"]
        old_frames={f for f,_ in obs[video].get(old,[])}
        alt_obs=obs[video].get(alt,[]); alt_frames={f for f,_ in alt_obs}
        if left not in old_frames or right not in old_frames: continue
        inside=[(f,d) for f,d in alt_obs if left < f < right]
        if len(inside) < math.ceil(MIN_COVERAGE*r["missing_frames"]): continue
        co=sorted(old_frames & alt_frames)
        lifetime_contained=bool(alt_obs) and min(alt_frames)>left and max(alt_frames)<right
        if not lifetime_contained and co: continue
        # Use center offset evidence already calculated by the gap scan; fall back to box motion comparison.
        offsets=[]
        for fr in r["alt_candidate"].get("frames",[]):
            value=fr.get("center_distance_over_diag",fr.get("center_distance_over_diagonal"))
            if value is not None: offsets.append(float(value))
        if not offsets:
            a_box=r["gap_candidate"]["endpoint_boxes"][0]; b_box=r["gap_candidate"]["endpoint_boxes"][1]
            for f,d in inside:
                t=(f-left)/max(1,right-left)
                interp=[(1-t)*a_box[i]+t*b_box[i] for i in range(4)]
                offsets.append(center_distance_over_diag(interp,d["xyxy"]))
        mean_offset=float(np.mean(offsets)) if offsets else 999.0
        by_frame={f:d for f,d in alt_obs}
        bridge_frames=sorted(f for f,_ in inside)
        old_by_frame={f:d for f,d in obs[video][old]}
        alt_first=by_frame[bridge_frames[0]]; alt_last=by_frame[bridge_frames[-1]]
        old_left=old_by_frame[left]; old_right=old_by_frame[right]
        left_iou=box_iou(old_left["xyxy"],alt_first["xyxy"])
        right_iou=box_iou(alt_last["xyxy"],old_right["xyxy"])
        left_shape=shape_similarity(old_left["xyxy"],alt_first["xyxy"])
        right_shape=shape_similarity(alt_last["xyxy"],old_right["xyxy"])
        left_center=center_distance_over_diag(old_left["xyxy"],alt_first["xyxy"])
        right_center=center_distance_over_diag(alt_last["xyxy"],old_right["xyxy"])
        endpoint_geom=float(np.mean([left_iou,right_iou,left_shape,right_shape,1/(1+left_center),1/(1+right_center)]))
        r.update({"alternate_first_frame":min(alt_frames),"alternate_last_frame":max(alt_frames),
                  "alternate_observation_count":len(alt_obs),"alternate_frames_inside_bridge":len(inside),
                  "alternate_frames_outside_bridge":sum(f<=left or f>=right for f in alt_frames),
                  "lifetime_contained_in_bridge":lifetime_contained,"co_detection_frames":len(co),
                  "co_detection_frame_samples":co[:20],"mean_center_offset":mean_offset,
                  "endpoint_geometry":{"left_iou":left_iou,"right_iou":right_iou,
                      "left_shape_similarity":left_shape,"right_shape_similarity":right_shape,
                      "left_center_offset_over_diag":left_center,"right_center_offset_over_diag":right_center,
                      "combined_similarity":endpoint_geom},
                  "endpoint_detection_rows":{"old_left":old_left,"alt_first":alt_first,
                      "alt_last":alt_last,"old_right":old_right},
                  "merge_safe":False,"review_status":"candidate_only_pending_visual_review"})
        # Include before/middle/after alternate observations and old endpoints, sorted, unique max 5.
        proposed=[left,bridge_frames[0],bridge_frames[len(bridge_frames)//2],bridge_frames[-1],right]
        # Ensure distinct frames and favor object movement samples, but keep five if possible.
        r["view_frames"]=list(dict.fromkeys(proposed))[:5]
        eligible.append(r)
    # Deduplicate repeated adjacent gap records for the same ID pair, keeping the best-ranked interval.
    def provisional_key(r):
        g=r["endpoint_geometry"]["combined_similarity"]
        return (r["coverage"],-r["mean_center_offset"],g)
    unique={}
    for r in eligible:
        key=(r["video"],r["old_id"],r["alternate_id"])
        if key not in unique or provisional_key(r)>provisional_key(unique[key]): unique[key]=r
    ranked=list(unique.values())
    ranked.sort(key=lambda r:(r["coverage"],-r["mean_center_offset"],r["endpoint_geometry"]["combined_similarity"]),reverse=True)
    # Persist the exact candidate shortlist before slower image extraction/rendering.
    shortlist = [{"video": r["video"], "class": r["class"], "old_id": r["old_id"],
                  "alternate_id": r["alternate_id"], "left_frame": r["left_frame"],
                  "right_frame": r["right_frame"], "missing_frames": r["missing_frames"],
                  "hits": r["hits"], "coverage": r["coverage"],
                  "mean_center_offset": r["mean_center_offset"],
                  "lifetime_contained_in_bridge": r["lifetime_contained_in_bridge"],
                  "co_detection_frames": r["co_detection_frames"],
                  "endpoint_geometry": r["endpoint_geometry"]} for r in ranked]
    (OUT_DIR / "shortlist_pre_render.json").write_text(json.dumps({
        "eligible_gap_rows": len(eligible), "unique_video_old_alt_pairs": len(unique),
        "fully_contained_lifetimes": sum(r["lifetime_contained_in_bridge"] for r in eligible),
        "eligible_rows": [{"video": r["video"], "class": r["class"], "old_id": r["old_id"],
                           "alternate_id": r["alternate_id"], "left_frame": r["left_frame"],
                           "right_frame": r["right_frame"], "coverage": r["coverage"],
                           "lifetime_contained_in_bridge": r["lifetime_contained_in_bridge"],
                           "co_detection_frames": r["co_detection_frames"]} for r in eligible],
        "ranked_unique_pairs": shortlist}, ensure_ascii=False, indent=2), encoding="utf-8")
    # Score fixed HSV crop descriptors for every eligible unique pair before choosing the top 30.
    for video in sorted({r["video"] for r in ranked}):
        items=[r for r in ranked if r["video"]==video]
        indexes=sorted({f for r in items for f in
                        (r["left_frame"],r["alternate_first_frame"],r["alternate_last_frame"],r["right_frame"])})
        with tempfile.TemporaryDirectory() as temp:
            images=extract_frames(manifests[video],indexes,Path(temp))
            for r in items:
                d=r["endpoint_detection_rows"]
                pairs=[]
                for f,row in ((r["left_frame"],d["old_left"]),
                              (r["alternate_first_frame"],d["alt_first"]),
                              (r["alternate_last_frame"],d["alt_last"]),
                              (r["right_frame"],d["old_right"])):
                    desc,q=hist_descriptor(images[f],row["xyxy"]); pairs.append((desc,q))
                sims=[appearance_similarity(pairs[0][0],pairs[1][0]),appearance_similarity(pairs[2][0],pairs[3][0])]
                valid=[x for x in sims if x is not None]
                r["appearance_similarity"]=float(np.mean(valid)) if valid else None
                r["appearance_pair_scores"]={"old_left_to_alt_first":sims[0],"alt_last_to_old_right":sims[1]}
                r["appearance_crop_quality"]=[q for _,q in pairs]
        print("appearance_scored",video,len(items),flush=True)
    # Final ordering uses fixed, explainable components; appearance breaks ties after geometry.
    ranked=sorted(ranked,key=lambda r:(r["coverage"],-r["mean_center_offset"],
                    r["endpoint_geometry"]["combined_similarity"],
                    -1 if r.get("appearance_similarity") is None else r["appearance_similarity"]),reverse=True)
    # Restore diverse selection while preserving global ranks.
    selected=[]; seen_videos=set(); seen_classes=set()
    for r in ranked:
        if r["video"] in seen_videos or r["class"] in seen_classes: continue
        selected.append(r); seen_videos.add(r["video"]); seen_classes.add(r["class"])
        if len(selected)>=30: break
    for r in ranked:
        if r in selected: continue
        if sum(x["video"]==r["video"] for x in selected)>=4: continue
        selected.append(r)
        if len(selected)>=30: break
    for i,r in enumerate(selected,1): r["rank"]=i
    sheets=render_contact(selected,manifests,frame_rows_by_video)
    eligible_pairs={(r["video"],r["old_id"],r["alternate_id"]) for r in eligible}
    summary={
        "version":99,"source":str(INPUT.relative_to(ROOT)),
        "candidate_definition":"same-class alternate detections occupy >=90% of missing frames in a same-ID gap; old ID observed at both gap endpoints; alternate full lifetime is strictly inside the gap OR has zero same-frame co-detections with old ID.",
        "counts":{"videos":len(report["videos"]),"same_id_long_gaps":sum(len(v["same_id_long_gaps"]) for v in report["videos"].values()),
            "high_coverage_gap_alternate_rows_before_lifetime_filter":len(raw),
            "eligible_gap_rows_after_endpoint_and_lifetime_filter":len(eligible),
            "eligible_unique_video_old_alt_pairs":len(eligible_pairs),
            "eligible_fully_contained_lifetimes":sum(r["lifetime_contained_in_bridge"] for r in eligible),
            "eligible_no_codetection_lifetimes":sum(r["co_detection_frames"]==0 for r in eligible),
            "eligible_unique_pairs_by_class":{c:sum(r["class"]==c for r in unique.values()) for c in sorted({r["class"] for r in unique.values()})},
            "eligible_unique_pairs_by_video":{v:sum(r["video"]==v for r in unique.values()) for v in sorted({r["video"] for r in unique.values()})},
            "top30_count":len(selected)},
        "ranking":"coverage descending, mean center offset ascending, endpoint box similarity descending, fixed HSV Bhattacharyya crop similarity descending; top-30 selection first diversifies video/class, then fills by rank with at most four candidates per video when possible.",
        "appearance_method":"inner-box HSV H-S histogram 12x4 plus V histogram 8 bins, fixed Bhattacharyya coefficient; ranking evidence only.",
        "merge_safe_count":0,"merge_safe_policy":"No candidate is marked merge-safe solely by descriptor scores. Visual exclusivity and object continuity require human confirmation; all rows remain candidate-only.",
        "sheets":sheets,
        "top30":[{k:v for k,v in r.items() if k not in ("gap_candidate","alt_candidate","endpoint_detection_rows")} for r in selected],
        "eligible_unique_pairs":[{k:v for k,v in r.items() if k not in ("gap_candidate","alt_candidate","endpoint_detection_rows")} for r in sorted(unique.values(),key=provisional_key,reverse=True)]
    }
    OUT_JSON.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary["counts"],ensure_ascii=False,indent=2),flush=True)
    print("WROTE",OUT_JSON,flush=True)


if __name__=="__main__": main()
