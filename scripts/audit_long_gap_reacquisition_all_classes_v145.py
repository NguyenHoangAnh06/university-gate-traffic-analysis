"""Candidate-only audit of long identity gaps in a repaired pseudo-label version.

This looks for (1) long gaps inside one track ID and (2) a different same-class
tracklet that could plausibly be the reappearing object. It never edits labels.
The geometric gates are intentionally broad; candidates require image review.
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path



ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
MAX_MISSING = 300  # up to 30 seconds at the 10 FPS sampled-label rate
MIN_MISSING = 6
CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}


def center(box):
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)


def build_spatial_index(points, cell_size=256.0):
    """Build an exact uniform-grid index so SciPy is not required."""
    cells = defaultdict(list)
    for index, (x, y) in enumerate(points):
        cells[(math.floor(x / cell_size), math.floor(y / cell_size))].append(index)
    return cells


def query_ball_point(index, points, point, radius, cell_size=256.0):
    x, y = point
    min_cell_x = math.floor((x - radius) / cell_size)
    max_cell_x = math.floor((x + radius) / cell_size)
    min_cell_y = math.floor((y - radius) / cell_size)
    max_cell_y = math.floor((y + radius) / cell_size)
    radius_sq = radius * radius
    result = []
    for cell_x in range(min_cell_x, max_cell_x + 1):
        for cell_y in range(min_cell_y, max_cell_y + 1):
            for item_index in index.get((cell_x, cell_y), ()):
                px, py = points[item_index]
                if (px - x) ** 2 + (py - y) ** 2 <= radius_sq:
                    result.append(item_index)
    return result


def box_diag(box):
    return max(1.0, math.hypot(box[2] - box[0], box[3] - box[1]))


def box_height(box):
    return max(1.0, box[3] - box[1])


def speed(points, which):
    """Median center velocity from up to three adjacent observations."""
    if which == "end":
        seq = points[-3:]
    else:
        seq = points[:3]
    values = []
    for (fa, ra), (fb, rb) in zip(seq, seq[1:]):
        dt = fb - fa
        if 0 < dt <= 2:
            ca, cb = center(ra["xyxy"]), center(rb["xyxy"])
            values.append(((cb[0] - ca[0]) / dt, (cb[1] - ca[1]) / dt))
    if not values:
        return None
    return (sum(v[0] for v in values) / len(values),
            sum(v[1] for v in values) / len(values))


def cosine(a, b):
    if a is None or b is None:
        return None
    na, nb = math.hypot(*a), math.hypot(*b)
    if na < 1e-6 or nb < 1e-6:
        return None
    return (a[0] * b[0] + a[1] * b[1]) / (na * nb)


def make_segments(track_points):
    segments = []
    for tid, points in track_points.items():
        points.sort(key=lambda p: p[0])
        current = [points[0]]
        for point in points[1:]:
            if point[0] - current[-1][0] - 1 > MAX_MISSING:
                segments.append(segment(tid, current))
                current = [point]
            else:
                current.append(point)
        segments.append(segment(tid, current))
    return segments


def segment(tid, points):
    first_f, first = points[0]
    last_f, last = points[-1]
    return {
        "track_id": tid,
        "class": first["class"],
        "start": first_f,
        "end": last_f,
        "length": len(points),
        "first": first,
        "last": last,
        "start_velocity": speed(points, "start"),
        "end_velocity": speed(points, "end"),
        "points": points,
    }


def audit_video(path):
    frames = []
    track_points = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for frame_index, line in enumerate(stream):
            record = json.loads(line)
            if int(record.get("canonical_frame_index", -1)) != frame_index:
                raise RuntimeError(f"Noncanonical frame order: {path.name}:{frame_index}")
            rows = record["detections"]
            frames.append(rows)
            for row in rows:
                if row.get("track_id") is not None and row.get("class") in CLASSES:
                    track_points[row["track_id"]].append((frame_index, row))

    # Internal dropouts: same ID has a before/after detection, then a long gap.
    same_id_gaps = []
    gap_bands = Counter()
    for tid, points in track_points.items():
        points.sort(key=lambda p: p[0])
        for (fa, a), (fb, b) in zip(points, points[1:]):
            missing = fb - fa - 1
            if not MIN_MISSING <= missing <= MAX_MISSING:
                continue
            diag = (box_diag(a["xyxy"]) + box_diag(b["xyxy"])) * 0.5
            ca, cb = center(a["xyxy"]), center(b["xyxy"])
            dist = math.hypot(cb[0] - ca[0], cb[1] - ca[1])
            hratio = box_height(b["xyxy"]) / box_height(a["xyxy"])
            band = "6-15" if missing <= 15 else "16-50" if missing <= 50 else "51-100" if missing <= 100 else "101-300"
            gap_bands[(a["class"], band)] += 1
            # Look inside the gap for another ID with same-class boxes along
            # the straight bridge between the endpoint boxes. This can expose
            # a likely ID handoff, but is not sufficient to change labels.
            alt_hits = defaultdict(list)
            if missing <= 100:
                for frame_index in range(fa + 1, fb):
                    t = (frame_index - fa) / (fb - fa)
                    pred = [x + (y - x) * t for x, y in zip(a["xyxy"], b["xyxy"])]
                    px, py = center(pred)
                    for row in frames[frame_index]:
                        alt = row.get("track_id")
                        if alt is None or alt == tid or row.get("class") != a["class"]:
                            continue
                        bx, by = center(row["xyxy"])
                        d = math.hypot(bx - px, by - py)
                        scale = max(1.0, box_diag(pred))
                        if d <= 0.65 * scale:
                            alt_hits[alt].append({"frame": frame_index, "center_distance_over_diag": round(d / scale, 3)})
            ranked_alt = sorted(
                ((len(hits), alt, hits) for alt, hits in alt_hits.items()),
                key=lambda q: (-q[0], q[1]),
            )
            same_id_gaps.append({
                "track_id": tid,
                "class": a["class"],
                "left_frame": fa,
                "right_frame": fb,
                "missing_frames": missing,
                "seconds_at_10fps": round(missing / 10, 1),
                "left_conf": a["conf"],
                "right_conf": b["conf"],
                "endpoint_distance_px": round(dist, 1),
                "endpoint_distance_over_mean_diagonal": round(dist / max(1.0, diag), 2),
                "endpoint_height_ratio": round(hratio, 3),
                "endpoint_boxes": [a["xyxy"], b["xyxy"]],
                "same_class_alternative_ids_inside_bridge": [
                    {"track_id": alt, "hits": len(hits), "frames": hits}
                    for _, alt, hits in ranked_alt[:3]
                ],
            })

    # Split a reused ID at long gaps, then query nearby predecessor endpoints.
    # Same-ID returns are reported above; the pair search here concerns a
    # different ID being assigned after the disappearance.
    segments = make_segments(track_points)
    by_class = defaultdict(list)
    for seg in segments:
        if seg["class"] in CLASSES:
            by_class[seg["class"]].append(seg)

    links = []
    stationary_diagnostics = []
    for label, class_segments in by_class.items():
        endpoints = [s for s in class_segments if s["length"] >= 1]
        if len(endpoints) < 2:
            continue
        tree_points = [center(s["last"]["xyxy"]) for s in endpoints]
        tree = build_spatial_index(tree_points)
        for target in class_segments:
            # The earlier tracklet must start a different ID and finish before
            # the target begins. Query broad spatially, then apply exact time,
            # size and movement gates.
            bxy = target["first"]["xyxy"]
            bcenter = center(bxy)
            bdiag = box_diag(bxy)
            search_radius = min(1450.0, max(180.0, 2.5 * bdiag + 0.35 * bdiag * MAX_MISSING))
            target_links = []
            target_stationary = []
            for j in query_ball_point(tree, tree_points, bcenter, search_radius):
                prior = endpoints[j]
                if prior["track_id"] == target["track_id"] or prior["end"] >= target["start"]:
                    continue
                missing = target["start"] - prior["end"] - 1
                if not MIN_MISSING <= missing <= MAX_MISSING:
                    continue
                axy = prior["last"]["xyxy"]
                adiag = box_diag(axy)
                acenter = center(axy)
                dist = math.hypot(bcenter[0] - acenter[0], bcenter[1] - acenter[1])
                hratio = box_height(bxy) / box_height(axy)
                if not 0.67 <= hratio <= 1.5:
                    continue
                heading = cosine(prior["end_velocity"], target["start_velocity"])
                va, vb = prior["end_velocity"], target["start_velocity"]
                speed_a = 0.0 if va is None else math.hypot(*va)
                speed_b = 0.0 if vb is None else math.hypot(*vb)
                dx, dy = bcenter[0] - acenter[0], bcenter[1] - acenter[1]
                displacement_cos_a = None
                displacement_cos_b = None
                if dist > 1e-6 and speed_a > 1e-6:
                    displacement_cos_a = (dx * va[0] + dy * va[1]) / (dist * speed_a)
                if dist > 1e-6 and speed_b > 1e-6:
                    displacement_cos_b = (dx * vb[0] + dy * vb[1]) / (dist * speed_b)
                # Require either coherent movement at both ends or an almost
                # stationary near-same-place return. Long-gap distance alone
                # is weak evidence, so broad remote matches are deliberately
                # excluded from the shortlist.
                move_gate = (
                    heading is not None and heading >= 0.82
                    and displacement_cos_a is not None and displacement_cos_a >= 0.65
                    and displacement_cos_b is not None and displacement_cos_b >= 0.65
                    and speed_a >= 0.06 * adiag and speed_b >= 0.06 * adiag
                    and dist / max(1, missing + 1) <= 0.45 * adiag
                    and dist <= min(1450.0, adiag * (2.5 + 0.40 * missing))
                    and 0.75 <= hratio <= 1.33
                )
                stationary_gate = (
                    dist <= max(24.0, 0.40 * adiag)
                    and 0.88 <= hratio <= 1.14
                    and missing <= 100
                )
                if not (move_gate or stationary_gate):
                    continue
                evidence_type = "coherent_endpoint_trajectory" if move_gate else "near_stationary_return_ambiguous"
                # Rank similar scale, coherent direction and close endpoint
                # displacement above candidates that only satisfy locality.
                scale_score = math.exp(-abs(math.log(hratio)))
                proximity_score = math.exp(-dist / max(adiag * (2 + 0.08 * missing), 1.0))
                heading_score = 0.5 if heading is None else max(0.0, min(1.0, (heading + 1.0) / 2.0))
                score = 0.40 * scale_score + 0.25 * proximity_score + 0.35 * heading_score
                if move_gate and score < 0.78:
                    continue
                if stationary_gate and score < 0.84:
                    continue
                candidate = {
                    "from_track_id": prior["track_id"],
                    "to_track_id": target["track_id"],
                    "class": label,
                    "from_interval": [prior["start"], prior["end"]],
                    "to_interval": [target["start"], target["end"]],
                    "missing_frames": missing,
                    "seconds_at_10fps": round(missing / 10, 1),
                    "from_length": prior["length"],
                    "to_length": target["length"],
                    "either_tracklet_is_1_to_5_boxes": prior["length"] <= 5 or target["length"] <= 5,
                    "from_conf": prior["last"]["conf"],
                    "to_conf": target["first"]["conf"],
                    "endpoint_distance_px": round(dist, 1),
                    "endpoint_distance_over_from_diagonal": round(dist / max(1.0, adiag), 2),
                    "height_ratio_to_over_from": round(hratio, 3),
                    "heading_cosine": None if heading is None else round(heading, 3),
                    "displacement_cosine_from": None if displacement_cos_a is None else round(displacement_cos_a, 3),
                    "displacement_cosine_to": None if displacement_cos_b is None else round(displacement_cos_b, 3),
                    "evidence_type": evidence_type,
                    "candidate_score_heuristic": round(score, 4),
                    "from_box": axy,
                    "to_box": bxy,
                    "review_status": "candidate_only_requires_source_image_review",
                }
                if move_gate:
                    target_links.append(candidate)
                else:
                    target_stationary.append(candidate)
            target_links.sort(key=lambda r: (-r["candidate_score_heuristic"], r["missing_frames"]))
            stationary_diagnostics.extend(sorted(
                target_stationary,
                key=lambda r: (-r["candidate_score_heuristic"], r["missing_frames"]),
            )[:1])
            links.extend(target_links[:3])
    links.sort(key=lambda r: (-r["candidate_score_heuristic"], r["missing_frames"]))
    same_id_gaps.sort(key=lambda r: (r["missing_frames"], r["endpoint_distance_over_mean_diagonal"]))
    return {
        "frame_count": len(frames),
        "track_ids": len(track_points),
        "track_segments": len(segments),
        "same_id_long_gaps": same_id_gaps,
        "same_id_gap_bands": {f"{c}|{b}": n for (c, b), n in sorted(gap_bands.items())},
        "different_id_reacquisition_candidates": links,
        "near_stationary_return_diagnostics": stationary_diagnostics,
        "candidate_counts_by_gap_band": dict(Counter(
            "6-15" if r["missing_frames"] <= 15 else "16-50" if r["missing_frames"] <= 50 else "51-100" if r["missing_frames"] <= 100 else "101-300"
            for r in links
        )),
        "candidate_counts_by_class": dict(Counter(r["class"] for r in links)),
        "candidate_counts_involving_short_tracklets": sum(r["either_tracklet_is_1_to_5_boxes"] for r in links),
        "stationary_diagnostic_count": len(stationary_diagnostics),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, default=145)
    args = parser.parse_args()
    source = ROOT / f"botsort_by_class_60_repaired_v{args.version}"
    out = ROOT / "gap_redetection_review" / f"long_gap_reacquisition_all_classes_v{args.version}.json"
    videos = {}
    for path in sorted(source.glob("*.jsonl")):
        videos[path.stem] = audit_video(path)
        print(path.stem,
              "same-ID gaps", len(videos[path.stem]["same_id_long_gaps"]),
              "different-ID candidates", len(videos[path.stem]["different_id_reacquisition_candidates"]),
              "short involved", videos[path.stem]["candidate_counts_involving_short_tracklets"],
              flush=True)
    if len(videos) != 13:
        raise RuntimeError(f"Expected 13 videos, found {len(videos)}")
    report = {
        "version": args.version,
        "source": source.name,
        "status": "candidate_only_not_label_edits",
        "frame_rate": "10 FPS canonical sampled labels",
        "search_scope": {
            "classes": sorted(CLASSES),
            "missed_frames_inclusive": [MIN_MISSING, MAX_MISSING],
            "duration_seconds_approx": [0.6, 30.0],
            "short_tracklets_included_in_pair_search": True,
        },
        "method": {
            "same_id_gaps": "Record every 6-300-frame dropout within an ID, endpoint motion/scale and nearby same-class alternate IDs along a linear endpoint bridge (for gaps up to 100 frames).",
            "different_id_pairs": "Shortlist only same-class, non-overlapping tracklet pairs with matching box scale and strong same-direction movement at both endpoints. Near-stationary same-place returns are kept separately as ambiguous diagnostics.",
            "limits": [
                "No appearance/ReID model was used; long-gap candidate links are especially ambiguous in crowded scenes.",
                "The heuristic score ranks review candidates; it is not a probability and must not be used to merge IDs automatically.",
                "A same-ID gap does not prove the object was visible in the missing frames.",
            ],
        },
        "videos": videos,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    total_gaps = sum(len(v["same_id_long_gaps"]) for v in videos.values())
    total_links = sum(len(v["different_id_reacquisition_candidates"]) for v in videos.values())
    short_links = sum(v["candidate_counts_involving_short_tracklets"] for v in videos.values())
    stationary = sum(v["stationary_diagnostic_count"] for v in videos.values())
    print(json.dumps({"videos": len(videos), "same_id_gaps": total_gaps,
                      "different_id_candidates": total_links,
                      "different_id_candidates_involving_1_5_box_tracklet": short_links,
                      "near_stationary_diagnostics": stationary,
                      "output": str(out)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()



