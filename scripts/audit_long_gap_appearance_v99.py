"""Add fixed HSV crop-similarity evidence to V99 long-gap candidates.

This is a ranking aid only; it does not accept or edit identity links.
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
INPUT = REVIEW / "long_gap_reacquisition_v99.json"
OUT_DIR = REVIEW / "long_gap_appearance_v99"
OUT_JSON = OUT_DIR / "appearance_ranked.json"
FPS = 10


def manifest_rows():
    with (PROJECT / "data" / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        return {row["video_id"]: row for row in csv.DictReader(f)}


def frame_expression(indexes):
    terms = [f"eq(n,{i})" for i in indexes]
    while len(terms) > 1:
        terms = [f"max({a},{b})" for a, b in zip(terms[::2], terms[1::2])] + (
            terms[-1:] if len(terms) % 2 else [])
    return terms[0]


def extract_frames(clip, indexes, folder):
    terms = frame_expression(indexes)
    filters = ["fps=10:round=up:start_time=0", f"select='{terms}'"]
    if clip.get("hdr_flag", "").lower() == "true":
        filters += ["zscale=t=linear:npl=100", "tonemap=tonemap=hable",
                    "zscale=t=bt709:p=bt709:m=bt709:r=tv"]
    source = PROJECT.parent / clip["source_path"]
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-hwaccel", "cuda", "-i", str(source),
        "-vf", ",".join(filters), "-fps_mode", "passthrough",
        "-frames:v", str(len(indexes)), str(folder / "%04d.jpg"),
    ], check=True)
    files = sorted(folder.glob("*.jpg"))
    if len(files) != len(indexes):
        raise RuntimeError(f"Expected {len(indexes)} frames, extracted {len(files)}")


def hist_descriptor(image, box, label):
    """Describe the inner object box using a small HSV histogram."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    bw, bh = x2 - x1, y2 - y1
    # Remove a small border to reduce background pixels in loose boxes.
    inset_x, inset_y = 0.08 * bw, 0.08 * bh
    xa, ya = max(0, int(x1 + inset_x)), max(0, int(y1 + inset_y))
    xb, yb = min(w, int(x2 - inset_x)), min(h, int(y2 - inset_y))
    crop = image[ya:yb, xa:xb]
    if crop.size == 0:
        return None, {"width": round(bw, 1), "height": round(bh, 1), "area": 0}
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Use H/S for chromatic evidence and V for dark/white objects. The bins
    # are fixed and broad, so this score ranks crops rather than classifying IDs.
    hs = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).astype(np.float32).ravel()
    vv = cv2.calcHist([hsv], [2], None, [8], [0, 256]).astype(np.float32).ravel()
    hs /= max(float(hs.sum()), 1e-9)
    vv /= max(float(vv.sum()), 1e-9)
    # Concatenate separate normalized distributions with fixed weights.
    desc = np.concatenate([math.sqrt(0.65) * np.sqrt(hs),
                           math.sqrt(0.35) * np.sqrt(vv)])
    saturation_fraction = float(np.count_nonzero(hsv[:, :, 1] >= 32)) / hsv.shape[0] / hsv.shape[1]
    quality = {
        "width": round(bw, 1),
        "height": round(bh, 1),
        "area": round(max(0, bw * bh), 1),
        "crop_pixels": int(crop.shape[0] * crop.shape[1]),
        "saturation_fraction": round(saturation_fraction, 3),
        "quality": "usable" if bw >= 20 and bh >= 24 and crop.shape[0] * crop.shape[1] >= 500 else "low_resolution",
    }
    return desc, quality


def bhattacharyya_similarity(a, b):
    # With sqrt-normalized histograms, the dot product is the Bhattacharyya coefficient.
    return float(np.clip(np.dot(a, b), 0.0, 1.0))


def crop_tile(image, box, title, color):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    pad = max(38, int(max(x2 - x1, y2 - y1) * 0.65))
    xa, ya = max(0, int(x1) - pad), max(0, int(y1) - pad)
    xb, yb = min(w, int(x2) + pad), min(h, int(y2) + pad)
    crop = image[ya:yb, xa:xb].copy()
    cv2.rectangle(crop, (max(0, int(x1) - xa), max(0, int(y1) - ya)),
                  (min(xb - xa - 1, int(x2) - xa), min(yb - ya - 1, int(y2) - ya)),
                  color, 2)
    crop = cv2.resize(crop, (260, 190), interpolation=cv2.INTER_AREA)
    cv2.rectangle(crop, (0, 0), (259, 25), (20, 22, 28), -1)
    cv2.putText(crop, title[:44], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (255, 255, 255), 1, cv2.LINE_AA)
    return crop


def render_sheets(rows, manifests, output_dir, stem):
    paths = []
    by_video = defaultdict(list)
    for rank, row in rows:
        by_video[row["video"]].append((rank, row))
    page_i = 0
    for video, items in by_video.items():
        indexes = sorted({row[side][frame_key]
                          for _, row in items
                          for side, frame_key in (("from", "last_frame"), ("to", "first_frame"))})
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            extract_frames(manifests[video], indexes, folder)
            images = {frame: cv2.imread(str(folder / f"{n:04d}.jpg"))
                      for n, frame in enumerate(indexes, 1)}
            for start in range(0, len(items), 6):
                pairs = []
                for rank, row in items[start:start + 6]:
                    left_frame = row["from"]["last_frame"]
                    right_frame = row["to"]["first_frame"]
                    left = crop_tile(images[left_frame], row["from"]["last_detection"]["xyxy"],
                                     f'{video} f{left_frame} ID{row["from_track_id"]}',
                                     (50, 220, 50))
                    right = crop_tile(images[right_frame], row["to"]["first_detection"]["xyxy"],
                                      f'f{right_frame} ID{row["to_track_id"]}',
                                      (0, 170, 255))
                    pair = np.hstack([left, right])
                    header = (f'#{rank} {row["class"]} gap {row["gap_seconds_at_10fps"]:.1f}s '
                              f'geom {row["score"]:.2f} HSV {row["appearance_similarity"]:.2f} '
                              f'{row["appearance_quality"]}')
                    cv2.rectangle(pair, (0, 0), (519, 25), (20, 22, 28), -1)
                    cv2.putText(pair, header[:78], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                                (255, 255, 255), 1, cv2.LINE_AA)
                    pairs.append(pair)
                while len(pairs) < 6:
                    pairs.append(np.zeros_like(pairs[0]))
                sheet = np.vstack(pairs)
                page_i += 1
                target = output_dir / f"{stem}_{page_i:02d}.jpg"
                if not cv2.imwrite(str(target), sheet):
                    raise RuntimeError(f"Could not write {target}")
                paths.append(str(target.relative_to(ROOT)))
    return paths


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = json.loads(INPUT.read_text(encoding="utf-8"))
    candidates = [row for row in report["candidates"] if row["unique_best_edge"]]
    # Appearance comparison runs over every geometry-unique candidate. It is
    # never treated as an identity decision.
    manifests = manifest_rows()
    by_video = defaultdict(list)
    for row in candidates:
        by_video[row["video"]].append(row)

    scored = []
    for video, rows in by_video.items():
        indexes = sorted({row[side][frame_key]
                          for row in rows
                          for side, frame_key in (("from", "last_frame"), ("to", "first_frame"))})
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            extract_frames(manifests[video], indexes, folder)
            images = {frame: cv2.imread(str(folder / f"{n:04d}.jpg"))
                      for n, frame in enumerate(indexes, 1)}
            if any(image is None for image in images.values()):
                raise RuntimeError(f"Could not decode selected frame for {video}")
            for row in rows:
                left = images[row["from"]["last_frame"]]
                right = images[row["to"]["first_frame"]]
                left_desc, left_q = hist_descriptor(left, row["from"]["last_detection"]["xyxy"], row["class"])
                right_desc, right_q = hist_descriptor(right, row["to"]["first_detection"]["xyxy"], row["class"])
                if left_desc is None or right_desc is None:
                    similarity = None
                    quality = "unavailable"
                else:
                    similarity = round(bhattacharyya_similarity(left_desc, right_desc), 4)
                    quality = "usable" if left_q["quality"] == right_q["quality"] == "usable" else "low_resolution"
                scored.append({
                    **row,
                    "appearance_similarity": similarity,
                    "appearance_quality": quality,
                    "appearance_method": "fixed HSV H-S (12x4) plus V (8-bin) Bhattacharyya coefficient",
                    "appearance_endpoints": {"from": left_q, "to": right_q},
                    "appearance_use": "ranking_evidence_only",
                })
        print(video, "unique_candidates", len(rows), "appearance_scored", sum(r["video"] == video for r in scored), flush=True)

    scored.sort(key=lambda r: (r["appearance_similarity"] is not None,
                               r["appearance_similarity"] if r["appearance_similarity"] is not None else -1),
                reverse=True)
    high_quality = [r for r in scored if r["appearance_quality"] == "usable"]
    low_quality = [r for r in scored if r["appearance_quality"] == "low_resolution"]
    # Render compact, distinct score tails for direct visual inspection.
    top = [(i + 1, row) for i, row in enumerate(high_quality[:24])]
    bottom_rows = list(reversed(high_quality[-24:]))
    bottom = [(i + 1, row) for i, row in enumerate(bottom_rows)]
    top_sheets = render_sheets(top, manifests, OUT_DIR, "highest_hsv_similarity")
    low_sheets = render_sheets(bottom, manifests, OUT_DIR, "lowest_hsv_similarity")

    result = {
        "version": 99,
        "source_candidates": str(INPUT.relative_to(ROOT)),
        "geometry_candidate_total": len(report["candidates"]),
        "geometry_unique_best_candidates": len(candidates),
        "appearance_scored_candidates": len(scored),
        "appearance_usable_resolution": len(high_quality),
        "appearance_low_resolution": len(low_quality),
        "appearance_similarity_summary": {
            "minimum": min(r["appearance_similarity"] for r in scored if r["appearance_similarity"] is not None),
            "median": float(np.median([r["appearance_similarity"] for r in scored if r["appearance_similarity"] is not None])),
            "maximum": max(r["appearance_similarity"] for r in scored if r["appearance_similarity"] is not None),
            "over_0_90": sum(r["appearance_similarity"] >= 0.90 for r in scored if r["appearance_similarity"] is not None),
        },
        "method": "Inner endpoint box HSV histograms; fixed H-S 12x4 and V 8 bins; Bhattacharyya coefficient in [0,1].",
        "warning": "Similarity ranks crop color distributions only; similar clothing/vehicles and background contamination cause false matches. No pair is accepted, merged, or edited from this score.",
        "sheets": {"highest_24_usable_resolution": top_sheets, "lowest_24_usable_resolution": low_sheets},
        "candidates": scored,
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in (
        "geometry_candidate_total", "geometry_unique_best_candidates",
        "appearance_scored_candidates", "appearance_usable_resolution",
        "appearance_low_resolution", "appearance_similarity_summary")}, ensure_ascii=False), flush=True)
    print("Wrote", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
