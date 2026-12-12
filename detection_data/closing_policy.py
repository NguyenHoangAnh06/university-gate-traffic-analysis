"""Apply the approved final train-only cuts after checking cumulative data loss."""

from collections import Counter, defaultdict

from detection_data.dataset import annotation_record
from detection_data.decisions import PENDING_REPRESENTATIVE, SCENE_CANDIDATE
from detection_data.sources import CLASSES

GROUPS = ("exact_duplicate_gt_conflict", "suspected_cross_split_scene", "suspected_cross_split_near_duplicate")


def loss_budget(before, after):
    def loss(original, retained):
        dropped = original - retained
        return {"original": original, "retained": retained, "dropped": dropped,
                "percent": 100 * dropped / original if original else 0.0,
                "over_limit": 100 * dropped > original}

    checks = {"images": loss(before["images"], after["images"]),
              "valid_target_boxes": loss(before["valid_target_boxes"], after["valid_target_boxes"]),
              "small_boxes": loss(before["target_area_bins"]["small"], after["target_area_bins"]["small"])}
    checks["classes"] = {name: loss(before["target_boxes_by_class"][name],
                                   after["target_boxes_by_class"][name]) for name in CLASSES}
    checks["over_limit"] = [name for name, item in checks.items()
                            if name != "classes" and item["over_limit"]]
    checks["over_limit"].extend(name for name, item in checks["classes"].items() if item["over_limit"])
    return checks


def identify(pair, indexed):
    first, second = pair["first_image"], pair["second_image"]
    if pair["disposition"] == "pending_representative_keep_both":
        assert {indexed[p]["image_id"].split(":")[-1] for p in (first, second)} == set(PENDING_REPRESENTATIVE)
        return GROUPS[0], (first, second)
    if pair["method"] == "source_scene_candidate":
        paths = [p for p in (first, second) if indexed[p]["image_id"].endswith(":" + SCENE_CANDIDATE)]
        assert len(paths) == 1
        return GROUPS[1], tuple(paths)
    if pair["method"] == "near_dhash" and pair["classification"] == "unresolved":
        left, right = indexed[first], indexed[second]
        if (left["split"] == "train") != (right["split"] == "train"):
            return GROUPS[2], (first if left["split"] == "train" else second,)
    return None, ()


def apply_closing_policy(output, rows, stats, pairs, queue, decisions, *, metric, empty, make_decision):
    indexed = {row["source_image_path"]: row for row in rows}
    by_group = defaultdict(set)
    evidence = defaultdict(list)
    pair_candidates = {}
    for pair in pairs:
        group, paths = identify(pair, indexed)
        if not paths:
            continue
        key = pair["first_image"], pair["second_image"]
        pair_candidates[key] = (group, paths)
        for path in paths:
            by_group[indexed[path]["dataset"], group].add(path)
            peer = key[1] if path == key[0] else key[0]
            evidence[group, path].append(peer)

    results, held = {}, set()
    for dataset in ("bdd100k", "visdrone2019"):
        subset = stats[f"{dataset}/train"]
        before, after = subset["before"], subset["after"]
        plans = {}
        with (output / dataset / "annotations/train.jsonl.gz").open("rb") as stream:
            for group in GROUPS:
                candidates = sorted(path for path in by_group[dataset, group] if indexed[path]["supervised_train"])
                if not candidates:
                    continue
                removed = empty()
                for path in candidates:
                    row = indexed[path]
                    metric(row, annotation_record(stream, row), removed)
                projected = {key: value - removed[key] for key, value in after.items()}
                impact = loss_budget(before, projected)
                plans[group] = {"candidate_images": len(candidates), "projected": impact,
                                "additional_valid_target_boxes": removed["valid_target_boxes"],
                                "additional_boxes_by_class": dict(removed["target_boxes_by_class"]),
                                "additional_small_boxes": removed["target_area_bins"]["small"],
                                "decision": "held_over_limit" if impact["over_limit"] else "applied"}
                print(f"{dataset} {group}: {len(candidates):,} images; {plans[group]['decision']}; "
                      f"over limit: {', '.join(impact['over_limit']) or 'none'}", flush=True)
                if impact["over_limit"]:
                    held.update(candidates)
                    continue
                after = projected
                for path in candidates:
                    row = indexed[path]
                    assert row["split"] == "train"
                    row.update(status="quarantined", included_in_split=False, supervised_train=False,
                               negative_eligible=False, needs_review=False)
                    decision_id = "D03" if group == GROUPS[0] else "D02"
                    row["cleaning_decision_ids"] = sorted({*row["cleaning_decision_ids"], decision_id})
                    basis = ("Confirmed identical pixels; neither conflicting GT has a clear preference."
                             if group == GROUPS[0] else "Precaution only; source overlap or duplicate is unconfirmed.")
                    decisions.append(make_decision(dataset, "train", row["image_id"], path, decision_id,
                                                   "quarantined", group, row["source_annotation_file"],
                                                   related=" | ".join(sorted(evidence[group, path])),
                                                   evidence="reports/data_cleaning/leakage_cases.csv", detail=basis))
        subset["after"] = after
        results[dataset] = {"plans": plans, "final": loss_budget(before, after)}

    for row in rows:
        path = row["source_image_path"]
        if row["split"] == "train":
            row["needs_review"] = path in held and row["supervised_train"]
            if row["status"] == "pending_review" and not row["needs_review"]:
                row["status"] = "accepted"
    for dataset in results:
        train = [row for row in rows if row["dataset"] == dataset and row["split"] == "train"]
        for phase in ("before", "after"):
            active = train if phase == "before" else [row for row in train if row["supervised_train"]]
            split_metrics = stats[f"{dataset}/train"][phase]
            split_metrics["statuses"] = Counter(row["status"] for row in active)
            split_metrics["pending_review_images"] = sum(row["needs_review"] for row in active)

    dispositions = {}
    for pair in pairs:
        key = pair["first_image"], pair["second_image"]
        if key in pair_candidates:
            group, paths = pair_candidates[key]
            if any(indexed[path]["supervised_train"] for path in paths):
                action = "held_over_loss_limit"
                assert any(path in held for path in paths)
            else:
                action = ("quarantined_exact_gt_conflict" if group == GROUPS[0] else
                          "train_quarantined_precaution")
            pair["disposition"] = action
            dispositions[(*sorted(key), pair["method"])] = action
        elif pair["classification"] == "unresolved":
            pair["disposition"] = "accepted_unverified_keep_membership"

    for review in queue:
        path, related = review["image_path"], review["related_image_path"]
        key = (*sorted((path, related)), review["issue"])
        if key in dispositions:
            status = dispositions[key]
        elif review["issue"] == "zero_side":
            status = "resolved_quarantined" if not indexed[path]["included_in_split"] else "resolved_invalid_ignore_retained"
        else:
            status = "accepted_unverified"
        review["status"] = status
        review["proposed_action"] = {
            "held_over_loss_limit": "Kept in train; request approval before applying the full over-limit group.",
            "train_quarantined_precaution": "Train only and precautionary; duplicate or scene overlap remains unconfirmed.",
            "quarantined_exact_gt_conflict": "Both exact copies quarantined; no clear GT preference.",
            "resolved_quarantined": "Image quarantined; source annotation unchanged.",
            "resolved_invalid_ignore_retained": "Image and raw region retained; degenerate geometry inactive.",
            "accepted_unverified": "Recorded as an accepted limitation; no annotation change.",
        }[status]
    return results
