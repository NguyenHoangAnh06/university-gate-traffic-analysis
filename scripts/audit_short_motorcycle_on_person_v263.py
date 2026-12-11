"""Rank 1-5-box motorcycle tracks whose boxes are repeatedly inside person boxes.

This is a cross-video review queue only. Geometry does not prove a false
positive because riders and pedestrians can overlap motorcycles in the image.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
LABELS = ROOT / "botsort_by_class_60_repaired_v263"
AUDIT = ROOT / "gap_redetection_review" / "short_track_audit_v263.json"
OUT = ROOT / "gap_redetection_review" / "short_motorcycle_on_person_review_queue_v263.json"
VERSION = 263


def intersection_over_area(inner, outer):
    x1 = max(inner[0], outer[0])
    y1 = max(inner[1], outer[1])
    x2 = min(inner[2], outer[2])
    y2 = min(inner[3], outer[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    return inter / max(area, 1e-9)


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    audit = json.loads(AUDIT.read_text(encoding="utf-8-sig"))
    if audit.get("version") != VERSION or audit.get("source") != LABELS.name:
        raise AssertionError(f"Expected the V{VERSION} short-track audit")
    target_ids = {}
    track_meta = {}
    for video, entry in audit["videos"].items():
        ids = set()
        for track in entry.get("short_tracks", []):
            if track.get("class") == "motorcycle" and 1 <= int(track.get("length", len(track.get("detections", [])))) <= 5:
                tid = int(track["track_id"])
                ids.add(tid)
                track_meta[video, tid] = {"length": int(track.get("length", len(track.get("detections", [])))),
                                          "frames": track.get("frames", [])}
        target_ids[video] = ids

    groups = defaultdict(list)
    frame_count = Counter()
    videos = sorted(LABELS.glob("*.jsonl"))
    if len(videos) != 13:
        raise AssertionError(f"Expected 13 V263 videos, got {len(videos)}")
    for path in videos:
        video = path.stem
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {video}:{frame}")
                detections = record.get("detections", [])
                people = [d for d in detections if d.get("class") == "person"]
                motorcycles = [d for d in detections
                               if d.get("class") == "motorcycle"
                               and d.get("track_id") in target_ids[video]]
                for moto in motorcycles:
                    mb = moto["xyxy"]
                    ma = area(mb)
                    if ma <= 0:
                        continue
                    for person in people:
                        pb = person["xyxy"]
                        pa = area(pb)
                        if pa <= 0 or ma / pa > 0.65:
                            continue
                        contain = intersection_over_area(mb, pb)
                        if contain < 0.80:
                            continue
                        # Explicitly linked rider boxes are semantically expected; keep them out of this queue.
                        linked = (person.get("rider_vehicle_track_id") == moto.get("track_id")
                                  and person.get("role_review") == "rider_candidate")
                        if linked:
                            continue
                        tid = int(moto["track_id"])
                        key = (video, tid)
                        groups[key].append({
                            "frame": frame,
                            "motorcycle_box": mb,
                            "motorcycle_confidence": moto.get("conf"),
                            "person_track_id": person.get("track_id"),
                            "person_box": pb,
                            "person_confidence": person.get("conf"),
                            "motorcycle_containment_by_person": round(contain, 4),
                            "motorcycle_area_over_person_area": round(ma / pa, 4),
                            "person_role_review": person.get("role_review"),
                        })
                        frame_count[video] += 1

    candidates = []
    for (video, tid), matches in groups.items():
        distinct_frames = sorted({int(x["frame"]) for x in matches})
        candidates.append({
            "video": video,
            "track_id": tid,
            "class": "motorcycle",
            **track_meta[video, tid],
            "matching_frames": distinct_frames,
            "matching_frame_count": len(distinct_frames),
            "person_box_matches": matches,
            "verdict": "PENDING_VISUAL_REVIEW",
        })
    candidates.sort(key=lambda x: (-x["matching_frame_count"], x["video"], x["track_id"]))
    payload = {
        "version": VERSION,
        "labels_source": LABELS.name,
        "short_track_source": "1-5 observations, motorcycle class",
        "screen": {
            "motorcycle_area_over_person_area_max": 0.65,
            "motorcycle_box_containment_by_person_min": 0.80,
            "explicitly_linked_rider_candidates_excluded": True,
        },
        "candidate_track_count": len(candidates),
        "matching_detections": sum(len(x["person_box_matches"]) for x in candidates),
        "candidate_tracks_by_video": dict(Counter(x["video"] for x in candidates)),
        "warning": "Geometry only creates a cross-video review queue; do not delete rows without source-frame confirmation.",
        "candidates": candidates,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("candidate_track_count", "matching_detections", "candidate_tracks_by_video")}, ensure_ascii=False, indent=2))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()

