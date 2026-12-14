"""Evaluate the externally selected five-observation publication rule."""
import argparse
from collections import Counter
from pathlib import Path

from benchmark_tracking import CLASSES, identity, matches, ratio, score_input, split, write
from probe_tracking_confirmation import filter_tracks
from report_tracking_benchmark import load


def summarize(reference, predicted):
    data, ignored = score_input(reference, predicted)
    counts = identity(data)
    tp = sum(len(matches(scores, .5)) for scores in data["similarity_scores"])
    return Counter(**counts, ignored=ignored, known_detection_tp=tp,
                   known_observations=data["num_gt_dets"], raw_output_boxes=sum(map(len, predicted)))


def remove_short_assigned(frames, max_length=5):
    lengths = Counter(box["track_id"] for row in frames for box in row if box["assigned"])
    return [[box for box in row if not box["assigned"] or lengths[box["track_id"]] > max_length]
            for row in frames]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--short-only", action="store_true")
    args = parser.parse_args()
    labels = Path(__file__).resolve().parents[1] / "data/final_v268_truck_bus_reviewed_25/labels/roi"
    result = {}
    variant = "assigned_length_gt5" if args.short_only else "online5"
    for method in ("botsort", "bytetrack"):
        totals = {"all": Counter(), variant: Counter()}
        clips = {}
        for path in sorted((args.baseline / method).glob("*.jsonl")):
            raw, references = load(path), load(labels / path.name)
            if [r["frame_idx"] for r in raw] != [r["frame_idx"] for r in references]:
                raise ValueError(f"Frame mismatch: {path.name}")
            raw, references = ([split(row["detections"]) for row in source] for source in (raw, references))
            by_class = {}
            for cls in CLASSES:
                pred, ref = [row[cls] for row in raw], [row[cls] for row in references]
                trials = {"all": pred, variant: remove_short_assigned(pred) if args.short_only else filter_tracks(pred, 5, "online")}
                stats = {name: summarize(ref, trial) for name, trial in trials.items()}
                by_class[cls] = {name: dict(**scores, **ratio(scores)) for name, scores in stats.items()}
                for name, scores in stats.items():
                    totals[name].update(scores)
            clips[path.stem] = by_class
            print(method, path.stem, flush=True)
        if len(clips) != 11:
            raise ValueError("Expected all 11 benchmark clips")
        result[method] = dict(totals={name: dict(**scores, **ratio(scores)) for name, scores in totals.items()},
                              clips=clips)
    write(args.output, dict(reference="reviewed25 pseudo-IDs", selected_on="prespecified 1–5 frame check" if args.short_only else "Yangon",
                            publication_observations=5, methods=result))


if __name__ == "__main__":
    main()

