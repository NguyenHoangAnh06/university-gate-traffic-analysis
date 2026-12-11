from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from assemble_final_data_v268 import active_regions, roi_contains, validate_detection

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "data" / "final_v268"
TARGET = SOURCE.with_name("final_v268_truck_reviewed")
REPORT = PROJECT / "reports" / "truck_visual_audit_20261208"


def json_line(record):
    return json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"


def load_plans(plan_path=None):
    plans = defaultdict(lambda: defaultdict(list))
    if plan_path is not None:
        for edit in json.loads(plan_path.read_text(encoding="utf-8-sig")):
            plans[edit["video"]][edit["frame"]].append(edit)
        return plans
    for campus in ("huce", "hust", "neu", "vutm"):
        path = REPORT / f"{campus}_fixes.json"
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        edits = payload if isinstance(payload, list) else payload.get("plan", payload.get("changes"))
        for edit in edits:
            if not edit["video"].startswith(campus + "_"):
                raise ValueError(f"Unexpected video in {path}: {edit}")
            plans[edit["video"]][edit["frame"]].append(edit)
    return plans


def apply_edits(detections, roi_indices, edits, history, class_ids):
    edited = dict(enumerate(detections))
    seen = set()
    edited_ids = set()
    next_index = len(detections)
    for edit in edits:
        action = edit["action"]
        value = edit.get("value")
        if action == "add":
            track_id = value.get("track_id") if isinstance(value, dict) else None
            if type(track_id) is not int or track_id <= 0 or value.get("class") not in class_ids:
                raise ValueError(f"Invalid addition: {edit}")
            edited[next_index] = value
            edited_ids.add(track_id)
            history.write(json_line({**edit, "full_index": next_index, "before": None, "after": value}))
            next_index += 1
            continue
        if "full_index" in edit:
            index = edit["full_index"]
        else:
            roi_index = edit["index"]
            if not 0 <= roi_index < len(roi_indices):
                raise ValueError(f"Invalid ROI index: {edit}")
            index = roi_indices[roi_index]
        key = (index, action)
        if key in seen or index not in edited:
            raise ValueError(f"Duplicate or incompatible edit: {edit}")
        seen.add(key)
        before = edited[index]
        after = dict(before)
        if action == "class" and value in class_ids and value != before["class"]:
            after["class"] = value
        elif action == "id" and type(value) is int and value > 0:
            after["track_id"] = value
            edited_ids.add(value)
        elif action == "box" and isinstance(value, list) and len(value) == 4:
            after["xyxy"] = value
        elif action == "remove":
            after = None
        else:
            raise ValueError(f"Invalid edit: {edit}")
        if after is None:
            del edited[index]
        else:
            edited[index] = after
        history.write(json_line({**edit, "full_index": index, "before": before, "after": after}))
    result = list(edited.values())
    counts = Counter(d.get("track_id") for d in result)
    if any(counts[track_id] > 1 for track_id in edited_ids):
        raise ValueError(f"ID collision: {edits}")
    return result


def export_video(source_dir, video, stage, manifest, roi, plans, history):
    names = ("full", "roi", "mot_roi")
    paths = [stage / "labels" / name / f"{video}{'.txt' if name == 'mot_roi' else '.jsonl'}" for name in names]
    yolo_dir = stage / "labels" / "yolo_roi" / video
    yolo_dir.mkdir()
    class_ids = manifest["class_ids"]
    stats = Counter(edited_frames=0)
    used_frames = set()
    with (
        (source_dir / "labels" / "full" / f"{video}.jsonl").open(encoding="utf-8") as src_full,
        (source_dir / "labels" / "roi" / f"{video}.jsonl").open(encoding="utf-8") as src_roi,
        paths[0].open("w", encoding="utf-8", newline="\n") as dst_full,
        paths[1].open("w", encoding="utf-8", newline="\n") as dst_roi,
        paths[2].open("w", encoding="utf-8", newline="\n") as dst_mot,
    ):
        for frame, (full_line, roi_line) in enumerate(zip(src_full, src_roi, strict=True)):
            full, old_roi = json.loads(full_line), json.loads(roi_line)
            if full["frame_idx"] != frame or old_roi["frame_idx"] != frame:
                raise ValueError(f"Frame order mismatch: {video} frame {frame}")
            width, height = full["width"], full["height"]
            regions = active_regions(roi[video], frame)
            source = full["detections"]
            roi_indices = [i for i, d in enumerate(source) if roi_contains(d, regions)]
            if [source[i] for i in roi_indices] != old_roi["detections"]:
                raise ValueError(f"ROI mismatch: {video} frame {frame}")
            if frame in plans:
                used_frames.add(frame)
                full["detections"] = apply_edits(source, roi_indices, plans[frame], history, class_ids)
                for edit in plans[frame]:
                    if edit["action"] in {"box", "add"}:
                        updated = edit["value"] if edit["action"] == "add" else {"xyxy": edit["value"]}
                        full_box_correction = (
                            edit["action"] == "box"
                            and "full_index" in edit
                            and edit.get("allow_outside_roi") is True
                        )
                        if full_box_correction:
                            validate_detection({**source[edit["full_index"]], **updated}, width, height)
                        elif not roi_contains(updated, regions):
                            raise ValueError(f"Corrected box leaves the release ROI: {video} frame {frame}")
                stats["edited_frames"] += 1
            new_roi = [d for d in full["detections"] if roi_contains(d, regions)]
            dst_full.write(json_line(full))
            dst_roi.write(json_line({**old_roi, "detections": new_roi}))
            yolo = []
            for d in new_roi:
                validate_detection(d, width, height)
                cls = class_ids[d["class"]]
                x1, y1, x2, y2 = d["xyxy"]
                yolo.append(f"{cls} {(x1+x2)/(2*width):.7f} {(y1+y2)/(2*height):.7f} {(x2-x1)/width:.7f} {(y2-y1)/height:.7f}\n")
                if d.get("track_id") is not None:
                    dst_mot.write(f"{frame+1},{d['track_id']},{x1:.3f},{y1:.3f},{x2-x1:.3f},{y2-y1:.3f},1,{cls},1.000,-1\n")
                    stats["roi_mot_rows"] += 1
            (yolo_dir / f"{frame:06}.txt").write_text("".join(yolo), encoding="utf-8")
            stats.update(frames=1, full_boxes=len(full["detections"]), roi_boxes=len(new_roi), roi_yolo_boxes=len(yolo))
            stats["roi_truck_boxes"] += sum(d["class"] == "truck" for d in new_roi)
            stats["roi_bus_boxes"] += sum(d["class"] == "bus" for d in new_roi)
    if used_frames != set(plans) or stats["frames"] != manifest["per_video"][video]["frames"]:
        raise ValueError(f"Incomplete export for {video}")
    manifest["per_video"][video].update(stats)
    print(video, dict(stats), flush=True)


def copy_frame(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return dst


def main():
    parser = argparse.ArgumentParser(description="Publish reviewed V268 vehicle corrections.")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--target", type=Path, default=TARGET)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    source_dir, target = args.source, args.target
    if target.exists():
        raise FileExistsError(target)
    plans = load_plans(args.plan)
    manifest = json.loads((source_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    roi = json.loads((source_dir / "roi_config.json").read_text(encoding="utf-8"))["videos"]
    videos = manifest["videos_included"]
    if set(plans) - set(videos):
        raise ValueError("Edits reference videos outside the release")
    stage = target.with_name(f"{target.name}.partial.{os.getpid()}")
    stage.mkdir()
    for folder in ("full", "roi", "mot_roi", "yolo_roi"):
        (stage / "labels" / folder).mkdir(parents=True)
    for name in ("manifest.csv", "roi_config.json", "labels/classes.txt"):
        shutil.copy2(source_dir / name, stage / name)
    shutil.copytree(source_dir / "frame_mapping", stage / "frame_mapping")
    with (stage / "label_changes.jsonl").open("w", encoding="utf-8", newline="\n") as history:
        for video in videos:
            export_video(source_dir, video, stage, manifest, roi, plans.get(video, {}), history)
    shutil.copytree(source_dir / "frames", stage / "frames", copy_function=copy_frame)
    for video in videos:
        count = manifest["per_video"][video]["frames"]
        images = {path.stem for path in (stage / "frames" / video).glob("*.jpg")}
        labels = {path.stem for path in (stage / "labels" / "yolo_roi" / video).glob("*.txt")}
        if images != labels or len(images) != count:
            raise ValueError(f"Image/label mismatch: {video}")
    manifest.update(
        dataset="CampusFlow-MOT V268 with visually reviewed ROI vehicle corrections",
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        label_state="V268 pseudo-labels with confirmed ROI vehicle corrections. Ambiguous and missed objects may remain.",
        parent_dataset=source_dir.name,
        truck_review_edits=sum(len(edits) for frames in plans.values() for edits in frames.values()),
    )
    for key, source in (("full_boxes_total", "full_boxes"), ("roi_boxes_total", "roi_boxes"), ("mot_roi_rows_total", "roi_mot_rows"), ("roi_truck_boxes_total", "roi_truck_boxes"), ("roi_bus_boxes_total", "roi_bus_boxes")):
        manifest[key] = sum(x.get(source, 0) for x in manifest["per_video"].values())
    (stage / "dataset_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (stage / "README.md").write_text(
        "# CampusFlow-MOT V268 with reviewed vehicle labels\n\n"
        "This release applies visually confirmed corrections within the benchmark ROI. "
        "It includes 10 FPS frames and matching full and ROI JSONL, YOLO, and tracked MOT exports. "
        "Treat the shared frame files as read-only.\n\n"
        "Ambiguous candidates and undetected vehicle instances may remain. "
        "Full JSONL reflects the same approved ROI corrections and carries forward annotations outside the ROI. "
        "See label_changes.jsonl for each edit and dataset_manifest.json for release totals.\n",
        encoding="utf-8",
    )
    stage.rename(target)
    print(target, flush=True)


if __name__ == "__main__":
    main()

