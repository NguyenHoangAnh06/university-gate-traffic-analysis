"""Select supplemental rules on remaining dev groups and report paired held-out counts."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def micro_f1(counts):
    denominator = 2 * counts["tp"] + counts["fp"] + counts["fn"]
    return 2 * counts["tp"] / denominator if denominator else 0


def summarize(rows):
    by_group = defaultdict(Counter)
    rules = set()
    for row in rows:
        key = (row["focus"], row["size"], row["variant"])
        rules.add(key)
        by_group[row["group"], key].update({k: row[k] for k in ("tp", "fp", "fn")})
    groups = sorted({group for group, _ in by_group})
    base = sorted(key for key in rules if key[-1] == "baseline")[0]
    output = []
    for group in groups:
        anchor = by_group[group, base]
        if any(by_group[group, key] != anchor for key in rules if key[-1] == "baseline"):
            raise ValueError(f"Baseline mismatch within {group}")
        ranking = sorted(rules, key=lambda key: (
            -micro_f1(sum((by_group[g, key] for g in groups if g != group), Counter())),
            key[-1] != "baseline", key,
        ))
        best = ranking[0]
        candidate = by_group[group, best]
        output.append(dict(group=group, rule=best, baseline=anchor, candidate=candidate,
                           delta_pp=100 * (micro_f1(candidate) - micro_f1(anchor))))
    pooled_base = sum((row["baseline"] for row in output), Counter())
    pooled_candidate = sum((row["candidate"] for row in output), Counter())
    return dict(folds=output, baseline=pooled_base, candidate=pooled_candidate,
                delta_pp=100 * (micro_f1(pooled_candidate) - micro_f1(pooled_base)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf8"))
    source_rows = data["rows"] if isinstance(data, dict) else data
    rows = [dict({"focus": "both", "size": "all"}, **row) for row in source_rows]
    result = summarize(rows)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
