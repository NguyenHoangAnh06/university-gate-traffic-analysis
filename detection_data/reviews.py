"""Rebuild the complete dHash candidate queue without removing images by hash similarity."""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import PurePosixPath

import numpy as np

from detection_data.decisions import PENDING_REPRESENTATIVE, SCENE_CANDIDATE, VIS_LEAK, excluded, pair_evidence
from detection_data.sources import AUDIT, audit_key, exact_groups, groups, read_csv


def review_row(item, issue, evidence, proposed, status="pending_review", related="", classification="", aid=""):
    dataset, split, image_path = item
    stem = PurePosixPath(image_path).stem
    return dict(dataset=dataset, split=split, image_id=f"{dataset}:{split}:{stem}", image_path=image_path,
                source_annotation_id=aid, source_annotation_file="", original_annotation="",
                issue=issue, evidence=evidence, proposed_action=proposed, status=status,
                related_image_path=related, leakage_classification=classification)


def near_pairs(images):
    """Four disjoint 16-bit bands guarantee recall for Hamming distance <=3."""
    entries = list(images)
    values = np.array([int(images[path][2]["dhash"], 16) for path in entries], dtype=np.uint64)
    for band in range(4):
        codes = (values >> np.uint64(16 * band)) & np.uint64(65535)
        order = np.argsort(codes, kind="stable")
        sorted_codes = codes[order]
        edges = np.r_[0, np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1, len(values)]
        for left, right in zip(edges, edges[1:]):
            idx = order[left:right]
            if len(idx) < 2:
                continue
            # Work in slices to keep memory bounded if an image fingerprint is common.
            for start in range(0, len(idx), 64):
                a = idx[start:start + 64, None]
                b = idx[None, :]
                delta = values[a] ^ values[b]
                mask = (a < b) & (np.bitwise_count(delta) <= 3)
                for earlier in range(band):
                    mask &= ((delta >> np.uint64(16 * earlier)) & np.uint64(65535)) != 0
                for i, j in zip(*np.nonzero(mask)):
                    yield tuple(sorted((entries[int(a[i, 0])], entries[int(b[0, j])]))), int(delta[i, j]).bit_count()


def build_reviews(inventories):
    images = {item["path"]: (dataset, split, item)
              for (dataset, split), records in inventories.items() for item in records}
    by_stem = {PurePosixPath(path).stem: path for path in images}
    manual = pair_evidence()
    pairs, queue = [], []
    exact = set()
    pending = set()
    counts = Counter()

    def item(path):
        dataset, split, _ = images[path]
        return dataset, split, path

    def emit(first, second, method, status, evidence, disposition, hamming=""):
        pairs.append(dict(first_image=first, second_image=second, method=method, hamming_distance=hamming,
                          classification=status, evidence=evidence, disposition=disposition))
        counts[status] += 1
        if "pending" in disposition:
            selected = next((path for path in (first, second) if path in images and images[path][1] == "train"), first)
            other = second if selected == first else first
            row = review_row(item(selected), method, evidence, disposition, related=other, classification=status)
            queue.append(row)
            pending.update(path for path in (first, second) if path in images)

    for digest, paths in sorted(exact_groups().items()):
        for first, second in combinations(sorted(paths), 2):
            if images[first][2]["sha256"] != digest or images[second][2]["sha256"] != digest:
                raise ValueError("Exact duplicate evidence has changed")
            exact.add((first, second))
            drop = next((excluded(PurePosixPath(path).stem) for path in (first, second)
                         if excluded(PurePosixPath(path).stem) is not None), None)
            if drop:
                action = f"train_exclusion:{drop[2]}"
                evidence = drop[3]
            elif all(images[path][1] == "train" for path in (first, second)):
                action = "pending_representative_keep_both"
                evidence = "reports/data_cleaning/visualizations/train_duplicate_2.jpg"
                if {PurePosixPath(path).stem for path in (first, second)} != set(PENDING_REPRESENTATIVE):
                    raise ValueError("Unreviewed exact train duplicate group differs from expected group")
            else:
                action = "preserve_official_membership"
                evidence = "reports/data_audit/visualizations/similarity_review_01.jpg"
            emit(first, second, "exact_sha256", "confirmed_duplicate", evidence, action)

    all_near = 0
    for pair, distance in near_pairs(images):
        all_near += 1
        if pair in exact:
            continue
        first, second = pair
        if pair in manual:
            status, evidence = manual.pop(pair)
            action = "train_exclusion" if status == "confirmed_duplicate" else "keep_both"
        else:
            status = "unresolved"
            evidence = f"dHash={distance}; candidate from locked DET inventory"
            action = "pending_visual_confirmation_keep_membership"
        emit(first, second, "near_dhash", status, evidence, action, distance)

    for (first, second), (status, evidence) in sorted(manual.items()):
        if status != "same_source":
            raise ValueError(f"Missing audited DET pair: {first}, {second}")
        emit(first, second, "det_mot_source", status, evidence, "no_action_det_only")
    emit(by_stem[SCENE_CANDIDATE], by_stem[VIS_LEAK], "source_scene_candidate", "unresolved",
         "Same filename prefix, but the original images show different layouts; clip provenance is unconfirmed.",
         "pending_source_confirmation_keep_membership")

    geometry_checks = 0
    for dataset, split in groups():
        for row in read_csv(AUDIT / f"issues/{audit_key(dataset, split)}.csv"):
            if row["issue"] == "missing_annotation":
                continue
            geometry_checks += 1
            path = row["image_path"]
            review = review_row(item(path), row["issue"], row["detail"],
                                "Verify the pictured entity and the source annotation before any change.",
                                aid=row["annotation_id"])
            if row["issue"] == "zero_side":
                review["evidence"] += " | reports/data_cleaning/visualizations/invalid_geometry_locations.jpg"
            queue.append(review)
            pending.add(path)

    for row in read_csv(AUDIT / "issues/review_findings.csv"):
        if row["issue"] not in {"possible_class_mismatch", "possible_missing_vehicle"}:
            continue
        path = row["image_path"]
        queue.append(review_row(item(path), row["issue"], f"{row['evidence']} | {row['observation']}",
                                "Independent review; preserve official validation annotations.",
                                aid=row["annotation_id"]))
        pending.add(path)
    return queue, pairs, pending, dict(counts, dhash_candidates_including_exact=all_near,
                                       geometry_review_events=geometry_checks)
