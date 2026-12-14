"""Check exact files, temporal similarity, and cross-source split overlap."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import PurePosixPath

import numpy as np

from scan_images import REPORT, STATS, groups
from audit_annotations import ISSUES, json_lines


def comparison(first, second):
    return " | ".join(sorted((first, second)))


def sequence_of(path, dataset, component):
    if component == "DET":
        return (path.stem if dataset == "BDD100K" else "_".join(path.stem.split("_")[:2])), None
    if dataset == "MOT20":
        return path.parent.parent.name, int(path.stem)
    if dataset == "BDD100K":
        return path.parent.name, int(path.stem.rsplit("-", 1)[-1])
    return path.parent.name.removeprefix("uav").removesuffix("_v"), int(path.stem)


def load(scope):
    for dataset, component, split, _ in groups():
        if scope == "core" and component != "DET" and dataset != "MOT20":
            continue
        group = f"{dataset}/{component}/{split}"
        source = STATS / f"images_{dataset}_{component}_{split}.jsonl.gz"
        for row in json_lines(source):
            path = PurePosixPath(row["path"])
            sequence, frame = sequence_of(path, dataset, component)
            yield group, row, sequence, frame


def near_candidates(paths, hashes, codes, group_names, sequence_ids, band_counts, maximum_bucket, output):
    """Four 16-bit bands cover all Hamming <=3 pairs in non-overflow buckets."""
    results = Counter()
    overflow = Counter()
    examples = Counter()
    largest = 0
    for band in range(4):
        shift = 16 * band
        keys = (hashes >> np.uint64(shift)) & np.uint64(65535)
        permutation = np.argsort(keys, kind="stable")
        sorted_keys = keys[permutation]
        boundaries = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1, len(hashes)]
        for left, right in zip(boundaries, boundaries[1:]):
            size = right - left
            if size < 2:
                continue
            largest = max(largest, int(size))
            if size > maximum_bucket:
                overflow[f"band_{band}_buckets"] += 1
                overflow[f"band_{band}_entries"] += int(size)
                continue
            index = permutation[left:right]
            ii, jj = np.triu_indices(size, 1)
            a, b = index[ii], index[jj]
            # Per-sequence adjacent frames are checked separately without indexing.
            separate = (sequence_ids[a] == 0) | (sequence_ids[a] != sequence_ids[b])
            a, b = a[separate], b[separate]
            delta = hashes[a] ^ hashes[b]
            mask = np.bitwise_count(delta) <= 3
            a, b, delta = a[mask], b[mask], delta[mask]
            # Count each pair in the first non-overflow matching band.
            for earlier in range(band):
                previous_keys = (hashes[a] >> np.uint64(16 * earlier)) & np.uint64(65535)
                earlier_match = ((delta >> np.uint64(16 * earlier)) & np.uint64(65535)) == 0
                mask = ~earlier_match | (band_counts[earlier][previous_keys] > maximum_bucket)
                a, b, delta = a[mask], b[mask], delta[mask]
            for ia, ib, distance in zip(a, b, np.bitwise_count(delta)):
                key = comparison(group_names[codes[ia]], group_names[codes[ib]])
                results[key] += 1
                if examples[key] < 25:
                    output.writerow((paths[ia], paths[ib], key, int(distance)))
                    examples[key] += 1
        print(f"Similarity index: band {band + 1}/4 complete", flush=True)
    return {"hamming_le_3_candidate_pairs": dict(results), "overflow": dict(overflow),
            "maximum_bucket": maximum_bucket, "largest_bucket": largest,
            "sampled_pairs_per_comparison_cap": 25}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("core", "all"), default="all")
    parser.add_argument("--max-bucket", type=int, default=160)
    args = parser.parse_args()
    ISSUES.mkdir(exist_ok=True)
    paths, hashes, codes, sequence_ids = [], [], [], []
    group_names, group_codes = [], {}
    sequences = defaultdict(set)
    sequence_codes = {}
    sha_first, duplicates = {}, defaultdict(list)
    adjacent = defaultdict(Counter)
    previous = {}
    for group, row, sequence, frame in load(args.scope):
        if group not in group_codes:
            group_codes[group] = len(group_names)
            group_names.append(group)
        path = row["path"]
        sequences[group].add(sequence)
        if "sha256" in row:
            sha = row["sha256"]
            first = sha_first.setdefault(sha, (group, path))
            if first[1] != path:
                if not duplicates[sha]:
                    duplicates[sha].append(first)
                duplicates[sha].append((group, path))
        if "dhash" not in row:
            continue
        digest = int(row["dhash"], 16)
        code = sequence_codes.setdefault((group, sequence), len(sequence_codes) + 1) if frame is not None else 0
        if frame is not None:
            before = previous.get(code)
            if before and before[0] + 1 == frame:
                distance = (before[1] ^ digest).bit_count()
                counts = adjacent[group]
                counts["pairs"] += 1
                counts["hamming_le_3"] += distance <= 3
                counts["hamming_le_8"] += distance <= 8
                counts[f"distance_{distance}"] += 1
            previous[code] = (frame, digest)
        paths.append(path)
        hashes.append(digest)
        codes.append(group_codes[group])
        sequence_ids.append(code)
    exact = Counter()
    with (ISSUES / f"exact_duplicates_{args.scope}.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(("sha256", "group", "image_path", "image_id", "issue", "severity"))
        for digest, entries in sorted(duplicates.items()):
            counts = Counter(group for group, _ in entries)
            for group, count in counts.items():
                exact[comparison(group, group)] += count * (count - 1) // 2
            for i, first in enumerate(sorted(counts)):
                for second in sorted(counts)[i + 1:]:
                    exact[comparison(first, second)] += counts[first] * counts[second]
            split_overlap = len({group.rsplit("/", 1)[-1] for group in counts}) > 1
            for group, path in entries:
                writer.writerow((digest, group, path, PurePosixPath(path).stem, "exact_duplicate_file",
                                 "HIGH" if split_overlap else "MEDIUM"))
    length = len(sha_first)
    del sha_first
    name_overlap = {}
    for i, first in enumerate(group_names):
        for second in group_names[i + 1:]:
            if first.split("/")[0] == second.split("/")[0]:
                shared = sorted(sequences[first] & sequences[second])
                if shared:
                    name_overlap[comparison(first, second)] = {"count": len(shared), "examples": shared[:10]}
    hashes = np.asarray(hashes, dtype=np.uint64)
    band_counts = [np.bincount(((hashes >> np.uint64(16 * i)) & np.uint64(65535)).astype(np.intp),
                               minlength=65536) for i in range(4)]
    with gzip.open(ISSUES / f"near_examples_{args.scope}.csv.gz", "wt", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("first_image", "second_image", "comparison", "hamming_distance"))
        near = near_candidates(paths, hashes, np.array(codes), group_names, np.array(sequence_ids),
                               band_counts, args.max_bucket, writer)
    out = dict(fingerprinted_images=len(paths), unique_sha256=length, exact_duplicate_groups=len(duplicates),
               exact_duplicate_file_pairs={k: v for k, v in exact.items() if v},
               sequence_or_source_name_overlap=name_overlap, adjacent_sequence_dhash=adjacent, near=near)
    (STATS / f"leakage_{args.scope}.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
