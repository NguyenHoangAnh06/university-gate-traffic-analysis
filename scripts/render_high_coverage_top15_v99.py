"""Render a fast geometry-first top-15 review of V99 gap-reacquisition candidates."""
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import audit_high_coverage_reacquisition_v99 as audit


PROJECT = audit.PROJECT
ROOT = audit.ROOT
LABELS = audit.LABELS
OUT = audit.OUT_DIR
SHORTLIST = OUT / "shortlist_pre_render.json"
SUMMARY = OUT / "top15_partial_review.json"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    shortlist = json.loads(SHORTLIST.read_text(encoding="utf-8"))
    candidates = [dict(row, rank=rank) for rank, row in enumerate(shortlist["ranked_unique_pairs"][:15], 1)]
    manifest = audit.manifest_rows()
    grouped = defaultdict(list)
    for row in candidates:
        grouped[row["video"]].append(row)

    # Read exact detections and the canonical-to-source PTS mapping only for the top 15.
    candidate_data = {}
    images_by_video = {}
    pts_checks = {}
    for video, rows in grouped.items():
        wanted_ids = {int(r["old_id"]) for r in rows} | {int(r["alternate_id"]) for r in rows}
        pending = {int(r["rank"]): {"old": {}, "alt": {}} for r in rows}
        source_map = {}
        with (LABELS / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for fi, line in enumerate(stream):
                rec = json.loads(line)
                source_map[fi] = (int(float(rec["source_frame_idx"])), float(rec["source_pts_ms"]))
                for row in rows:
                    if fi != int(row["left_frame"]) and fi != int(row["right_frame"]) and not (int(row["left_frame"]) < fi < int(row["right_frame"])):
                        continue
                    old_id, alt_id = int(row["old_id"]), int(row["alternate_id"])
                    for det in rec.get("detections", []):
                        tid = det.get("track_id")
                        if tid == old_id:
                            pending[int(row["rank"])]["old"][fi] = dict(det)
                        elif tid == alt_id:
                            pending[int(row["rank"])]["alt"][fi] = dict(det)
        # Each candidate gets old endpoints and first/middle/last bridge detections.
        for row in rows:
            rank = int(row["rank"]); state = pending[rank]
            alt_bridge = sorted(f for f in state["alt"] if int(row["left_frame"]) < f < int(row["right_frame"]))
            if not alt_bridge:
                raise RuntimeError(f"Top candidate has no alternate bridge hits: {video} #{rank}")
            view = list(dict.fromkeys([int(row["left_frame"]), alt_bridge[0], alt_bridge[len(alt_bridge)//2],
                                       alt_bridge[-1], int(row["right_frame"])]))
            row["view_frames"] = view
            candidate_data[rank] = {"row": row, "old": state["old"], "alt": state["alt"],
                                    "alt_bridge_frames": alt_bridge}
        wanted_frames = sorted({f for row in rows for f in row["view_frames"]})
        capture = cv2.VideoCapture(str(PROJECT.parent / manifest[video]["source_path"]))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video for {video}")
        images = {}
        deltas = []
        for frame in wanted_frames:
            source_idx, pts_ms = source_map[frame]
            capture.set(cv2.CAP_PROP_POS_FRAMES, source_idx)
            ok, image = capture.read()
            if not ok or image is None:
                raise RuntimeError(f"Cannot decode {video} canonical frame {frame} (source index {source_idx})")
            actual_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            deltas.append(abs(actual_ms - pts_ms))
            images[frame] = image
        capture.release()
        images_by_video[video] = images
        pts_checks[video] = {"frames_checked": len(wanted_frames), "max_abs_pts_delta_ms": round(max(deltas, default=0), 3),
                             "source_mapping": "JSONL canonical_frame_index -> source_frame_idx/source_pts_ms",
                             "status": "matched" if max(deltas, default=0) <= 250 else "ambiguous_check"}
        print("prepared", video, len(wanted_frames), "frames", "max PTS delta ms", pts_checks[video]["max_abs_pts_delta_ms"], flush=True)

    # Fixed HSV color evidence on the four endpoint/bridge crops. Low-resolution crops remain ambiguous.
    for rank, data in candidate_data.items():
        row = data["row"]; frames = row["view_frames"]
        old = data["old"]; alt = data["alt"]; images = images_by_video[row["video"]]
        pair_rows = [(frames[0], old[frames[0]]), (frames[1], alt[frames[1]]),
                     (frames[-2], alt[frames[-2]]), (frames[-1], old[frames[-1]])]
        descs, quality = [], []
        for frame, det in pair_rows:
            desc, q = audit.hist_descriptor(images[frame], det["xyxy"])
            descs.append(desc); quality.append(q)
        scores = [audit.appearance_similarity(descs[0], descs[1]), audit.appearance_similarity(descs[2], descs[3])]
        valid = [score for score in scores if score is not None]
        row["appearance_similarity"] = float(np.mean(valid)) if valid else None
        row["appearance_pair_scores"] = {"old_left_to_alt_first": scores[0], "alt_last_to_old_right": scores[1]}
        row["appearance_crop_quality"] = quality
        row["review_status"] = "candidate_only; human identity confirmation required"
        row["merge_safe"] = False

    # Keep the first 15 in the geometry ranking; appearance is supporting evidence only.
    pages = []
    for page_num, start in enumerate(range(0, len(candidates), 5), 1):
        page_rows = candidates[start:start+5]
        strips = []
        for row in page_rows:
            data = candidate_data[int(row["rank"])]; tiles=[]
            for frame in row["view_frames"]:
                old_det = data["old"].get(frame); alt_det = data["alt"].get(frame); detections=[]
                if old_det:
                    old_det = dict(old_det); old_det["role"] = "old"; detections.append(old_det)
                if alt_det:
                    alt_det = dict(alt_det); alt_det["role"] = "alt"; detections.append(alt_det)
                who = "old" if old_det and not alt_det else "alt" if alt_det and not old_det else "old+alt" if old_det and alt_det else "gap"
                tiles.append(audit.annotated_context(images_by_video[row["video"]][frame], detections, frame,
                                                    f'{row["video"]} #{row["rank"]} f{frame} {who}', size=(260,170)))
            strip=np.hstack(tiles)
            app=row["appearance_similarity"]
            header=(f'#{row["rank"]} {row["class"]} {row["old_id"]}->{row["alternate_id"]} '
                    f'gap {row["left_frame"]}-{row["right_frame"]} cov {row["coverage"]:.2f} '
                    f'offset {row["mean_center_offset"]:.2f} box {row["endpoint_geometry"]["combined_similarity"]:.2f} '
                    f'HSV {app:.2f}' if app is not None else f'#{row["rank"]} {row["class"]} {row["old_id"]}->{row["alternate_id"]} HSV unavailable')
            cv2.rectangle(strip,(0,0),(strip.shape[1]-1,26),(15,18,24),-1)
            cv2.putText(strip,header[:140],(5,18),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1,cv2.LINE_AA)
            strips.append(strip)
        sheet=np.vstack(strips)
        target=OUT/f"top15_partial_review_{page_num:02d}.jpg"
        cv2.imwrite(str(target),sheet); pages.append(str(target.relative_to(ROOT)))

    result={"source_shortlist":str(SHORTLIST.relative_to(ROOT)),"candidate_count":len(candidates),
            "ranking_basis":"first 15 by coverage, center offset, and endpoint geometry from the 60 unique-pair shortlist; HSV crop similarity is supporting evidence only",
            "pts_sanity_checks":pts_checks,"merge_safe_count":0,
            "review_policy":"No automated merge acceptance. Low-resolution, occluded, or ambiguous crops remain for human review.",
            "contact_sheets":pages,"top15":candidates}
    SUMMARY.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"candidate_count":len(candidates),"pages":pages,"pts_sanity_checks":pts_checks},ensure_ascii=False,indent=2),flush=True)
    print("WROTE",SUMMARY,flush=True)


if __name__ == "__main__":
    main()
