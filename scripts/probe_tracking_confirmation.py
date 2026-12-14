"""Compare delayed publication and offline short-track filtering on Yangon."""
import argparse
from collections import Counter
from pathlib import Path

from benchmark_tracking import identity, ratio, replay, score_input, split, write
from tune_bytetrack_yangon import read_sequences


def filter_tracks(frames, minimum, mode):
    if minimum == 1:
        return frames
    lengths = Counter(box["track_id"] for rows in frames for box in rows)
    seen = Counter()
    result = []
    for rows in frames:
        kept = []
        for box in rows:
            key = box["track_id"]
            seen[key] += 1
            count = lengths[key] if mode == "offline" else seen[key]
            if count >= minimum:
                kept.append(box)
        result.append(kept)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    dev = ("Yangon_II_12", "Yangon_II_23")
    holdout = "Yangon_II_34"
    scores = {}
    for name, (size, predictions, reference) in read_sequences(args.cache, args.dataset).items():
        frames = [split(dict(box, **{"class": "motorcycle"}) for box in rows) for rows in predictions]
        scores[name] = {}
        for method in ("bytetrack", "botsort"):
            tracked = replay(method, frames, size)["motorcycle"]
            for mode, minimum in [("all", 1)] + [(mode, n) for mode in ("online", "offline") for n in (2, 3, 4, 5, 6)]:
                filtered = filter_tracks(tracked, minimum, mode)
                data, _ = score_input(reference, filtered)
                counts = identity(data)
                scores[name][f"{method}:{mode}:{minimum}"] = dict(**counts, **ratio(counts),
                    boxes=sum(map(len, filtered)), removed=sum(map(len, tracked))-sum(map(len, filtered)))
    selected = {}
    for method in ("bytetrack", "botsort"):
        rows = {}
        for key in scores[dev[0]]:
            if key.split(":")[0] == method:
                counts = sum((Counter({k:scores[name][key][k] for k in ("IDTP","IDFP","IDFN")})
                              for name in dev), Counter())
                rows[key] = ratio(counts)["IDF1"]
        baseline = f"{method}:all:1"
        best = max(rows, key=lambda key: (rows[key], key == baseline))
        choice = best if rows[best] - rows[baseline] >= .005 else baseline
        selected[method] = dict(best=best, choice=choice, dev_idf1=rows, holdout=scores[holdout][choice],
                                baseline_holdout=scores[holdout][baseline])
    write(args.output, dict(dev=dev, holdout=holdout, selected=selected, scores=scores))


if __name__ == "__main__":
    main()
