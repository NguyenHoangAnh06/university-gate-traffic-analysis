"""Compare frozen offline and sequential trackers on identical complete CampusFlow clips."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from benchmark_tracking import CLASSES, METHODS, ratio, score_input, split, write
from report_tracking_benchmark import load as load_frames
from tracking_sparse_hota import sparse_hota


def load(path):
    return json.loads(path.read_bytes())


def pack(rows, hota):
    ids = Counter()
    clear = Counter()
    grouping = {}
    identity_by_class = {}
    for clip, result in rows.items():
        for cls, row in result["classes"].items():
            counts = {k: row[k] for k in ("IDTP", "IDFP", "IDFN")}
            ids.update(counts)
            identity_by_class.setdefault(cls, Counter()).update(counts)
            clear.update({k: row["CLEAR"][k] for k in ("IDSW", "Frag", "CLR_TP", "CLR_FP", "CLR_FN")})
            if row["HOTA"] is not None:
                grouping.setdefault(cls, {})[clip] = {
                    key: np.asarray(value) if isinstance(value, list) else value
                    for key, value in row["HOTA"].items()
                }
    support = clear["CLR_TP"] + clear["CLR_FN"]
    macro = [ratio(v)["IDF1"] for v in identity_by_class.values() if v["IDTP"]+v["IDFN"]]
    metrics = dict(**ids, **ratio(ids), **clear,
                   macro_IDF1=float(np.mean(macro)) if macro else None,
                   MOTA=1-(clear["CLR_FN"]+clear["CLR_FP"]+clear["IDSW"])/support if support else None)
    expected_classes = set(next(iter(rows.values()))["classes"]) if rows else set()
    if grouping and grouping.keys() == expected_classes and all(grouping[c].keys() == rows.keys() for c in expected_classes):
        combined = hota.combine_classes_class_averaged(
            {cls: hota.combine_sequences(values) for cls, values in grouping.items()},
            ignore_empty_classes=True)
        metrics.update({k: float(np.mean(combined[k])) for k in ("HOTA", "AssA", "DetA", "LocA")})
    return metrics


def paired_delta(left, right, clips):
    fields = ("IDTP", "IDFP", "IDFN")
    def totals(method):
        return np.asarray([[method["by_clip"][clip][field] for field in fields] for clip in clips])
    index = np.random.default_rng(2026).integers(len(clips), size=(10000, len(clips)))
    def pooled(arr):
        sample = arr[index].sum(axis=1)
        return 2 * sample[:, 0] / np.maximum(1, 2 * sample[:, 0] + sample[:, 1] + sample[:, 2])
    changes = pooled(totals(left)) - pooled(totals(right))
    return dict(delta_idf1=left["IDF1"]-right["IDF1"], clips=len(clips),
                by_clip={clip: left["by_clip"][clip]["IDF1"]-right["by_clip"][clip]["IDF1"] for clip in clips},
                bootstrap_95=np.quantile(changes, [.025, .975]).tolist() if len(clips) > 1 else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("offline", type=Path)
    parser.add_argument("--trackeval", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.trackeval.resolve()))
    from trackeval.metrics import HOTA
    hota = HOTA()
    references = Path(__file__).resolve().parents[1] / "data/final_v268_truck_bus_reviewed_25/labels/roi"
    manifest = load(args.baseline / "inputs.lock.json")
    clips = list(manifest["clips"])
    methods = {m: args.baseline / m for m in METHODS}
    methods["bytetrack_motion"] = args.offline / "bytetrack_motion"
    if args.partial:
        if not args.output:
            parser.error("--partial requires its own --output path")
        clips = [clip for clip in clips if all((path / f"{clip}.metrics.json").exists() for path in methods.values())]
        if not clips:
            raise ValueError("No clip with all sequential and offline results")
    output = {}
    for method, path in methods.items():
        rows = {clip: load(path / f"{clip}.metrics.json") for clip in clips}
        for clip, result in rows.items():
            missing = [cls for cls, row in result["classes"].items() if row["HOTA"] is None]
            if missing:
                ref = [split(row["detections"]) for row in load_frames(references / f"{clip}.jsonl")]
                pred = [split(row["detections"]) for row in load_frames(path / f"{clip}.jsonl")]
                for cls in missing:
                    data, _ = score_input([frame[cls] for frame in ref], [frame[cls] for frame in pred])
                    result["classes"][cls]["HOTA"] = sparse_hota(hota, data)
        output[method] = pack(rows, hota)
        output[method]["by_class"] = {
            cls: pack({key: dict(classes={cls: row["classes"][cls]}) for key, row in rows.items()}, hota)
            for cls in CLASSES
        }
        output[method]["by_lighting"] = {
            lighting: pack({key: row for key, row in rows.items() if {"dark": "night"}.get(row["lighting"], row["lighting"]) == lighting}, hota)
            for lighting in ("day", "night")
        }
        output[method]["by_site"] = {
            site: pack({clip: row for clip, row in rows.items() if clip.split("_")[0] == site}, hota)
            for site in sorted({clip.split("_")[0] for clip in clips})
        }
        output[method]["by_clip"] = {key: pack({key: row}, hota) for key, row in rows.items()}
    ranked = sorted(METHODS, key=lambda method: output[method]["IDF1"], reverse=True)
    offline = output["bytetrack_motion"]
    parent = output["bytetrack"]
    write(args.output or args.baseline.parent / "FINAL_COMPARISON.json",
          dict(reference="reviewed25 pseudo-identities", partial=args.partial, clips=clips, ranking_by_idf1=ranked,
               external_dev_selected_baseline="bytetrack",
               offline_delta_idf1_vs_bytetrack=offline["IDF1"] - parent["IDF1"],
               offline_pairwise=paired_delta(offline, parent, clips),
               top_baseline_pairwise=dict(first=ranked[0], second=ranked[1],
                   **paired_delta(output[ranked[0]], output[ranked[1]], clips)), methods=output))


if __name__ == "__main__":
    main()





