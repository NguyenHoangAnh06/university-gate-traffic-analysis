"""Evidence-backed decisions fixed for this audited release."""

from pathlib import PurePosixPath

from detection_data.sources import AUDIT, read_csv

BDD_LEAK = "abd2da13-659c6ce9"
VIS_LEAK = "0000331_00601_d_0000844"
BAD_CAR = "9999985_00000_d_0000020"
EMPTY_IGNORES = {("0000293_03401_d_0000939", "130"), ("9999999_00590_d_0000267", "89")}

# Only apply a train duplicate decision after viewing the two GT overlays.
REPRESENTATIVES = {
    "6e09762a-bab508de": ("559b242e-90cd7279", "train_duplicate_1.jpg",
                          "The kept GT covers individually visible distant traffic omitted in the other copy and fits the two foreground cars."),
    "9999950_00000_d_0000079": ("9999950_00000_d_10000080", "train_duplicate_3.jpg",
                                "Equal class counts. The lower car is cut by the image edge; the kept copy marks truncation and reaches the bottom edge."),
}

PENDING_REPRESENTATIVE = ("0000239_06450_d_0000017", "0000239_06950_d_0000018")
SCENE_CANDIDATE = "0000331_00601_d_0000827"


def excluded(stem):
    if stem == BDD_LEAK:
        return "D02", "exact_train_test_duplicate", "f8c5cd32-6a1fb52b", "reports/data_audit/visualizations/similarity_review_01.jpg"
    if stem == VIS_LEAK:
        return "D02", "confirmed_near_train_test_duplicate", "0000332_00600_d_0000028", "reports/data_audit/visualizations/similarity_review_04.jpg"
    if stem in REPRESENTATIVES:
        kept, figure, _ = REPRESENTATIVES[stem]
        return "D03", "duplicate_with_reviewed_gt", kept, f"reports/data_cleaning/visualizations/{figure}"
    return None


def pair_evidence():
    result = {}
    for row in read_csv(AUDIT / "issues/similarity_review_pairs.csv"):
        index = int(row["pair_id"])
        if index in {16, 53, 60, 61, 64, 68, 69, 70}:
            first, second = row["first_image"], row["second_image"]
            status = "confirmed_duplicate" if index == 16 else "different" if index == 53 else "same_source"
            result[tuple(sorted((first, second)))] = (status, f"reports/data_audit/visualizations/similarity_review_{(index - 1) // 5 + 1:02d}.jpg")
    return result
