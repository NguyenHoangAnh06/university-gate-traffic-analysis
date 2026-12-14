"""Render an explainable review queue for contained sparse-track duplicates."""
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
SOURCE = ROOT / "botsort_by_class_60_repaired_v222"
SCAN = GAP / "short_track_containment_duplicates_v222.json"
OUT = GAP / "short_track_containment_review_v223_batch1"
SOURCE_FRAMES = OUT / "source_frames"
FOCUS = OUT / "focus_tracks"
COUNT = 60
PER_CLASS = 30
PER_VIDEO = 8

renderer_path = Path(__file__).with_name("render_short_track_noise_review_v221_batch1.py")
spec = importlib.util.spec_from_file_location("sparse_renderer", renderer_path)
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)
renderer.SOURCE = SOURCE
renderer.OUT = OUT
renderer.SOURCE_FRAMES = SOURCE_FRAMES
renderer.FOCUS = FOCUS


def quality_key(row):
    return (
        -float(row["frame_coverage"]),
        -float(row["mean_candidate_containment"]),
        int(row["competing_keeper_count"]),
        -int(row["keeper_length"]),
        row["video"],
        int(row["candidate_track_id"]),
    )


def choose_candidates(reports):
    by_class_video = defaultdict(lambda: defaultdict(list))
    for row in sorted(reports, key=quality_key):
        by_class_video[row["class"]][row["video"]].append(row)
    selected = []
    selected_keys = set()
    by_class = Counter()
    by_video = Counter()
    class_order = ("motorcycle", "person")
    for label in class_order:
        cursors = Counter()
        target = min(PER_CLASS, sum(len(items) for items in by_class_video[label].values()))
        while by_class[label] < target:
            progress = False
            videos = sorted(by_class_video[label], key=lambda v: (by_video[v], v))
            for video in videos:
                if by_class[label] >= target:
                    break
                if by_video[video] >= PER_VIDEO:
                    continue
                items = by_class_video[label][video]
                while cursors[video] < len(items):
                    row = items[cursors[video]]
                    cursors[video] += 1
                    key = (video, int(row["candidate_track_id"]))
                    if key not in selected_keys:
                        selected_keys.add(key)
                        selected.append(row)
                        by_class[label] += 1
                        by_video[video] += 1
                        progress = True
                        break
            if not progress:
                break
    for row in sorted(reports, key=quality_key):
        if len(selected) >= COUNT:
            break
        video = row["video"]
        label = row["class"]
        key = (video, int(row["candidate_track_id"]))
        if key in selected_keys or by_video[video] >= PER_VIDEO or by_class[label] >= PER_CLASS:
            continue
        selected_keys.add(key)
        selected.append(row)
        by_class[label] += 1
        by_video[video] += 1
    return selected, by_class, by_video


def load_source_rows(selected):
    wanted_ids = defaultdict(set)
    wanted_frames = defaultdict(set)
    for row in selected:
        video = row["video"]
        candidate_id = int(row["candidate_track_id"])
        keeper_id = int(row["keeper_track_id"])
        wanted_ids[video].update((candidate_id, keeper_id))
        wanted_frames[video].update(int(frame) for frame in row["candidate_frames"])
    records = {}
    for video in wanted_ids:
        records[video] = {}
        with (SOURCE / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                if frame not in wanted_frames[video]:
                    continue
                record = json.loads(line)
                records[video][frame] = record
        if set(records[video]) != wanted_frames[video]:
            raise RuntimeError(f"Missing selected frames in {video}")
    return records


def make_tracks(selected, records):
    tracks = []
    for source in selected:
        video = source["video"]
        candidate_id = int(source["candidate_track_id"])
        keeper_id = int(source["keeper_track_id"])
        candidate_rows = []
        keeper_boxes = {}
        for frame in source["candidate_frames"]:
            frame = int(frame)
            matches = records[video][frame]["detections"]
            candidate = next((d for d in matches if d.get("track_id") is not None and int(d["track_id"]) == candidate_id), None)
            keeper = next((d for d in matches if d.get("track_id") is not None and int(d["track_id"]) == keeper_id), None)
            if candidate is None:
                raise RuntimeError(f"Missing candidate row {video}:{frame}:ID{candidate_id}")
            candidate_rows.append(candidate)
            if keeper is not None:
                keeper_boxes[str(frame)] = keeper["xyxy"]
        track = {
            "video": video,
            "class": source["class"],
            "track_id": candidate_id,
            "length": len(candidate_rows),
            "frames": [int(frame) for frame in source["candidate_frames"]],
            "boxes": [row["xyxy"] for row in candidate_rows],
            "detections": candidate_rows,
            "keeper_track_id": keeper_id,
            "keeper_length": int(source["keeper_length"]),
            "keeper_boxes": keeper_boxes,
            "frame_coverage": float(source["frame_coverage"]),
            "mean_candidate_containment": float(source["mean_candidate_containment"]),
            "competing_keeper_count": int(source["competing_keeper_count"]),
        }
        renderer.risk_for(track)
        tracks.append(track)
    return tracks


def annotated_crop(image, candidate_box, keeper_box=None):
    h, w = image.shape[:2]
    boxes = [candidate_box] + ([keeper_box] if keeper_box else [])
    x1 = min(float(b[0]) for b in boxes)
    y1 = min(float(b[1]) for b in boxes)
    x2 = max(float(b[2]) for b in boxes)
    y2 = max(float(b[3]) for b in boxes)
    pad = max(70, int(max(x2 - x1, y2 - y1) * 0.85))
    xa, ya = max(0, int(x1) - pad), max(0, int(y1) - pad)
    xb, yb = min(w, int(x2) + pad), min(h, int(y2) + pad)
    crop = image[ya:yb, xa:xb].copy()
    cb = [int(candidate_box[0] - xa), int(candidate_box[1] - ya), int(candidate_box[2] - xa), int(candidate_box[3] - ya)]
    cv2.rectangle(crop, (cb[0], cb[1]), (cb[2], cb[3]), (0, 255, 80), 3)
    if keeper_box:
        kb = [int(keeper_box[0] - xa), int(keeper_box[1] - ya), int(keeper_box[2] - xa), int(keeper_box[3] - ya)]
        cv2.rectangle(crop, (kb[0], kb[1]), (kb[2], kb[3]), (0, 165, 255), 3)
    return crop


def render_tracks(tracks, frame_counts, records):
    rendered = []
    contacts = []
    for rank, track in enumerate(tracks, 1):
        video = track["video"]
        candidate_id = int(track["track_id"])
        keeper_id = int(track["keeper_track_id"])
        observations = []
        for frame, detection in zip(track["frames"], track["detections"]):
            source_path = SOURCE_FRAMES / f"{video}_f{frame:04d}.jpg"
            image = cv2.imread(str(source_path))
            if image is None:
                raise RuntimeError(f"Missing source frame {source_path}")
            keeper_box = track["keeper_boxes"].get(str(frame))
            crop = annotated_crop(image, detection["xyxy"], keeper_box)
            observations.append(renderer.tile(
                crop,
                f"f{frame} | candidate ID{candidate_id} -> keeper ID{keeper_id}",
                f"inside={track['mean_candidate_containment']:.2f} | coverage={track['frame_coverage']:.2f} | keeper n={track['keeper_length']}",
                tile_w=360,
                tile_h=250,
            ))
        cols = min(3, max(1, len(observations)))
        rows = math.ceil(len(observations) / cols)
        sheet = np.full((rows * 250, cols * 360, 3), 24, dtype=np.uint8)
        for i, observation in enumerate(observations):
            y, x = (i // cols) * 250, (i % cols) * 360
            sheet[y:y + 250, x:x + 360] = observation
        filename = f"track_{rank:02d}_{video}_id{candidate_id}_in_{keeper_id}.jpg"
        focus_path = FOCUS / filename
        cv2.imwrite(str(focus_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 93])
        sample_index = min(range(len(track["frames"])), key=lambda i: float(track["detections"][i]["conf"]))
        sample_frame = track["frames"][sample_index]
        sample_image = cv2.imread(str(SOURCE_FRAMES / f"{video}_f{sample_frame:04d}.jpg"))
        sample_keeper = track["keeper_boxes"].get(str(sample_frame))
        contacts.append(renderer.tile(
            annotated_crop(sample_image, track["detections"][sample_index]["xyxy"], sample_keeper),
            f"#{rank} {video} {track['class']} ID{candidate_id} -> ID{keeper_id}",
            f"{track['length']} boxes | inside={track['mean_candidate_containment']:.2f} | cover={track['frame_coverage']:.2f}",
        ))
        candidate = dict(track)
        candidate.update({
            "review_index": rank,
            "sample_frame": sample_frame,
            "sample_box": track["detections"][sample_index]["xyxy"],
            "evidence_images": [f"focus_tracks/{filename}"],
            "context_frames": sorted({f for frame in track["frames"] for f in range(max(0, frame - 2), min(frame_counts[video], frame + 3))}),
            "verdict": "PENDING_VISUAL_REVIEW",
        })
        rendered.append(candidate)
    for page, start in enumerate(range(0, len(contacts), 12), 1):
        chunk = contacts[start:start + 12]
        rows = []
        for i in range(0, len(chunk), 3):
            row = chunk[i:i + 3]
            while len(row) < 3:
                row.append(np.full_like(contacts[0], 24))
            rows.append(np.hstack(row))
        cv2.imwrite(str(OUT / f"contact_page_{page:02d}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 93])
    return rendered


def main():
    if OUT.exists() and (OUT / "review_candidates.json").exists():
        raise FileExistsError(f"Containment review batch already exists: {OUT}")
    integrity = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if integrity.get("status") != "passed" or integrity.get("version") != 222:
        raise AssertionError("V222 integrity must pass before rendering containment review images")
    scan = json.loads(SCAN.read_text(encoding="utf-8"))
    if scan.get("source_version") != 222:
        raise AssertionError("Containment scan is not from V221")
    OUT.mkdir(exist_ok=True)
    SOURCE_FRAMES.mkdir(exist_ok=True)
    FOCUS.mkdir(exist_ok=True)
    selected_reports, class_counts, video_counts = choose_candidates(scan["candidates"])
    if not selected_reports:
        raise RuntimeError("No containment candidates selected")
    rows_by_video = load_source_rows(selected_reports)
    selected = make_tracks(selected_reports, rows_by_video)
    manifest = renderer.load_manifest()
    indices, frame_counts = renderer.extract_frames(selected, manifest)
    rendered = render_tracks(selected, frame_counts, rows_by_video)
    summary = {
        "version": 223,
        "source_version": 222,
        "review_batch_type": "same_class_sparse_box_containment",
        "review_candidates": len(rendered),
        "scan_candidate_count": scan["candidate_count"],
        "selected_classes": dict(class_counts),
        "selected_videos": dict(video_counts),
        "context_source_frames": sum(len(x) for x in indices.values()),
        "contact_pages": math.ceil(len(rendered) / 12),
        "focus_sheets": len(rendered),
        "source_integrity": "passed",
        "rule": "Candidates are 1-5-box tracks nested inside longer same-class tracks. Geometry prioritizes inspection only; no labels changed and containment alone is never a deletion rule.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "review_candidates.json").write_text(json.dumps(rendered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Review batch: {OUT}")


if __name__ == "__main__":
    main()
