"""Measure per-frame person-to-bike horizontal alignment for medium rider proposals."""

import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review/tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v97"
INPUT = ROOT / "gap_redetection_review/unlinked_rider_tracks_v95.json"
OUTPUT = ROOT / "gap_redetection_review/medium_rider_centering_v98.json"
MIN_PERSON_MEDIAN = 0.45
MIN_BIKE_MEDIAN = 0.45


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, round((len(values) - 1) * q))]


def main():
    audit = json.loads(INPUT.read_text(encoding="utf-8"))
    report = {"source_version": 97, "selection": {"person_conf_median": MIN_PERSON_MEDIAN,
             "bike_conf_median": MIN_BIKE_MEDIAN}, "videos": {}}
    total = Counter()
    for video, tiers in audit["videos"].items():
        cases = [case for case in tiers["medium"]
                 if case["person_conf_median"] >= MIN_PERSON_MEDIAN
                 and case["bike_conf_median"] >= MIN_BIKE_MEDIAN]
        needs = defaultdict(list)
        offsets = [[] for _ in cases]
        for index, case in enumerate(cases):
            pid, bid = case["person_track_id"], case["motorcycle_track_id"]
            for frame in range(case["start"], case["end"] + 1):
                needs[frame].append((index, pid, bid))

        source = SOURCE / f"{video}.jsonl"
        with source.open(encoding="utf-8") as stream:
            for frame_index, line in enumerate(stream):
                requests = needs.get(frame_index)
                if not requests:
                    continue
                rows = json.loads(line)["detections"]
                ids = {row["track_id"]: row for row in rows if row.get("track_id") is not None}
                for index, pid, bid in requests:
                    person, bike = ids.get(pid), ids.get(bid)
                    if person is None or bike is None or person["class"] != "person" or bike["class"] != "motorcycle":
                        raise ValueError(f"Missing candidate pair {video}:{frame_index}:{pid}/{bid}")
                    px = (person["xyxy"][0] + person["xyxy"][2]) / 2
                    bx = (bike["xyxy"][0] + bike["xyxy"][2]) / 2
                    bike_width = bike["xyxy"][2] - bike["xyxy"][0]
                    if bike_width <= 0:
                        raise ValueError(f"Invalid bike box {video}:{frame_index}:{bid}")
                    offsets[index].append(abs(px - bx) / bike_width)

        result = []
        counts = Counter()
        for case, values in zip(cases, offsets, strict=True):
            if len(values) != case["observations"]:
                raise ValueError(f"Incomplete geometry for {video}:{case['person_track_id']}")
            item = {
                **case,
                "horizontal_center_offset_ratio_median": round(percentile(values, .5), 4),
                "horizontal_center_offset_ratio_p90": round(percentile(values, .9), 4),
                "horizontal_center_offset_ratio_max": round(max(values), 4),
            }
            result.append(item)
            counts["segments"] += 1
            counts["observations"] += len(values)
            for threshold in (.15, .18, .20, .22, .25):
                if item["horizontal_center_offset_ratio_p90"] <= threshold:
                    counts[f"p90_le_{threshold:.2f}_segments"] += 1
                    counts[f"p90_le_{threshold:.2f}_observations"] += len(values)
        report["videos"][video] = {"counts": dict(counts), "segments": result}
        total.update(counts)
        print(video, dict(counts), flush=True)

    report["total"] = dict(total)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TOTAL", json.dumps(report["total"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
