"""Replay heavy-vehicle confidence protection on external groups."""
import json
from collections import Counter, defaultdict

from audit_campusflow_v2_baseline import CLASSES, OUTPUT, box_key, progress, suppress_by_class
from audit_campusflow_v2_small_tile_recall import external_frames
from score_frozen_campusflow import accumulate, row_from_counts
from summarize_campusflow_v2_supplements import summarize

POLICIES = {"baseline": {}, "bus": {"bus": .25}, "truck": {"truck": .25},
            "bus_truck": {"bus": .25, "truck": .25}, "car": {"car": .25},
            "all_vehicles": {"bus": .25, "truck": .25, "car": .25}}


def main():
    stats = defaultdict(Counter)
    done = 0
    try:
        for group, sample in external_frames():
            origins = {}
            for b in sample["before_merge"]:
                origins.setdefault(box_key(b, b["class_id"]), "crop" if "class" in b else "full")
            for label in CLASSES:
                truth = [b for b in sample["truth"] if b["label"] == label]
                candidates = [
                    (dict(b, **{"class": label}), origins[box_key(b, CLASSES[label])])
                    for b in sample["predictions"] if b["label"] == label
                ]
                for name, policy in POLICIES.items():
                    kept = suppress_by_class([
                        b for b, source in candidates if b["conf"] >= (
                            policy[label] if label in policy else (.1 if source == "full" else .5)
                        )
                    ], .55)
                    accumulate(truth, kept, stats[group,name,label])
            done += 1
            if done % 200 == 0:
                progress("Running vehicle confidence replay", done, 1448, "vehicle.")
        if done != 1448:
            raise ValueError(f"Expected 1448 dev frames, got {done}")
        rows = [dict(row_from_counts(g, label, c), focus="vehicles", size="all", variant=name)
                for (g,name,label),c in sorted(stats.items())]
        report = dict(rows=rows, heldout=summarize(rows), frames=done)
        (OUTPUT / "dev_vehicle_protection.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        progress("Complete vehicle confidence replay", done, 1448, "vehicle.")
    except Exception:
        progress("Vehicle confidence replay failed", done, 1448, "vehicle.")
        raise


if __name__ == "__main__":
    main()
