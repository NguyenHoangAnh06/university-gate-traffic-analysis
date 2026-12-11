#!/usr/bin/env python3
"""Run verified-GT self-match smoke checks for COCOeval and TrackEval."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def load_classes(path: Path) -> list[dict[str, Any]]:
    classes: list[dict[str, Any]] = []
    current_id: int | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("- id:"):
            current_id = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("name:") and current_id is not None:
            classes.append({"id": current_id, "name": stripped.split(":", 1)[1].strip()})
            current_id = None
    if not classes:
        raise RuntimeError(f"No classes found in {path}")
    return sorted(classes, key=lambda row: row["id"])


def run_coco_smoke(project_dir: Path) -> dict[str, Any]:
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise RuntimeError("pycocotools is missing from the annotation environment") from exc

    gt_path = project_dir / "gt/coco_detection.json"
    coco_gt = COCO(str(gt_path))
    detections = [
        {
            "image_id": annotation["image_id"],
            "category_id": annotation["category_id"],
            "bbox": annotation["bbox"],
            "score": 1.0,
        }
        for annotation in coco_gt.dataset.get("annotations", [])
        if not annotation.get("ignore", False) and not annotation.get("iscrowd", False)
    ]
    if not detections:
        raise RuntimeError("COCO self-match cannot run because there are no non-ignored GT boxes")
    coco_dt = coco_gt.loadRes(detections)
    evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
    evaluator.params.imgIds = coco_gt.getImgIds()
    evaluator.params.catIds = coco_gt.getCatIds()
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {
        "status": "passed",
        "gt_images": len(coco_gt.getImgIds()),
        "non_ignored_self_match_detections": len(detections),
        "categories": len(coco_gt.getCatIds()),
        "purpose": "format/evaluator smoke only; these self-match metrics are not model results",
    }


def run_trackeval_smoke(project_dir: Path, trackeval_root: Path) -> dict[str, Any]:
    if not (trackeval_root / "trackeval" / "__init__.py").is_file():
        raise RuntimeError(f"TrackEval source directory not found under {trackeval_root}")
    sys.path.insert(0, str(trackeval_root))
    try:
        import trackeval
    except ImportError as exc:
        raise RuntimeError(f"Could not import TrackEval from {trackeval_root}") from exc

    classes = load_classes(project_dir / "configs/classes.yaml")
    class_results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="campusflow_trackeval_smoke_") as temp_name:
        temp_root = Path(temp_name)
        for item in classes:
            class_name = item["name"]
            gt_root = project_dir / "gt/mot_trackeval_by_class" / class_name
            seqmap = gt_root / "seqmaps/CampusFlow-all.txt"
            if not seqmap.is_file():
                raise RuntimeError(f"Missing classwise TrackEval export: {seqmap}")
            sequence_names = [line.strip() for line in seqmap.read_text(encoding="utf-8").splitlines()[1:] if line.strip()]
            tracker_root = temp_root / class_name
            tracker_data = tracker_root / class_name / "data"
            tracker_data.mkdir(parents=True, exist_ok=True)

            matched_rows = 0
            for sequence_name in sequence_names:
                gt_file = gt_root / sequence_name / "gt/gt.txt"
                tracker_file = tracker_data / f"{sequence_name}.txt"
                output_rows: list[str] = []
                for line in gt_file.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    fields = [value.strip() for value in line.split(",")]
                    if len(fields) != 10:
                        raise RuntimeError(f"Expected 10 MOT columns in {gt_file}: {line!r}")
                    if int(float(fields[7])) != 1:
                        continue  # Do not copy class-8 ignore distractors into predictions.
                    prediction = fields[:6] + ["1.0", "-1", "-1", "-1"]
                    output_rows.append(",".join(prediction))
                    matched_rows += 1
                tracker_file.write_text("\n".join(output_rows) + ("\n" if output_rows else ""), encoding="utf-8")

            if not sequence_names:
                raise RuntimeError(f"No sequences in TrackEval seqmap for {class_name}")
            dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
            dataset_config.update(
                {
                    "BENCHMARK": "CampusFlow",
                    "SPLIT_TO_EVAL": "all",
                    "GT_FOLDER": str(gt_root),
                    "TRACKERS_FOLDER": str(tracker_root),
                    "TRACKERS_TO_EVAL": [class_name],
                    "TRACKER_SUB_FOLDER": "data",
                    "SEQMAP_FILE": str(seqmap),
                    "OUTPUT_FOLDER": str(temp_root / "results" / class_name),
                    "OUTPUT_SUB_FOLDER": "",
                    "PRINT_CONFIG": False,
                    "DO_PREPROC": True,
                    "SKIP_SPLIT_FOL": True,
                }
            )
            eval_config = trackeval.Evaluator.get_default_eval_config()
            eval_config.update(
                {
                    "USE_PARALLEL": False,
                    "PRINT_RESULTS": False,
                    "PRINT_ONLY_COMBINED": True,
                    "PRINT_CONFIG": False,
                    "TIME_PROGRESS": False,
                    "OUTPUT_SUMMARY": False,
                    "OUTPUT_DETAILED": False,
                    "PLOT_CURVES": False,
                }
            )
            dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
            metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
            result, messages = trackeval.Evaluator(eval_config).evaluate([dataset], metrics)
            tracker_messages = messages.get("MotChallenge2DBox", {}) if isinstance(messages, dict) else {}
            failures = {tracker_name: message for tracker_name, message in tracker_messages.items() if message != "Success"}
            if failures:
                raise RuntimeError(f"TrackEval reported errors for {class_name}: {failures}")
            if not isinstance(result, dict) or "MotChallenge2DBox" not in result:
                raise RuntimeError(f"TrackEval returned no result for class {class_name}")
            class_results[class_name] = {
                "status": "passed",
                "sequences": len(sequence_names),
                "non_ignored_self_match_boxes": matched_rows,
                "purpose": "format/evaluator smoke only; these self-match metrics are not model results",
            }
    return {"status": "passed", "classes": class_results, "trackeval_root": str(trackeval_root)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trackeval-root", type=Path, required=True, help="Pinned TrackEval source checkout")
    parser.add_argument("--output", type=Path, default=Path("reports/evaluator_smoke.json"))
    args = parser.parse_args()
    project_dir = Path(__file__).resolve().parents[1]

    validation = subprocess.run(
        [
            sys.executable,
            str(project_dir / "scripts/08_validate_gt.py"),
            "--require-verified",
            "--check-images",
        ],
        cwd=project_dir,
        text=True,
        capture_output=True,
    )
    if validation.stdout:
        print(validation.stdout, end="")
    if validation.stderr:
        print(validation.stderr, file=sys.stderr, end="")
    if validation.returncode:
        raise SystemExit("Refusing evaluator smoke run: verified GT gate failed")

    export = subprocess.run(
        [sys.executable, str(project_dir / "scripts/09_export_coco_mot.py")],
        cwd=project_dir,
        text=True,
        capture_output=True,
    )
    if export.stdout:
        print(export.stdout, end="")
    if export.stderr:
        print(export.stderr, file=sys.stderr, end="")
    if export.returncode:
        raise SystemExit("Refusing evaluator smoke run: COCO/MOT export failed")

    coco_result = run_coco_smoke(project_dir)
    trackeval_result = run_trackeval_smoke(project_dir, args.trackeval_root.resolve())
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "ground_truth_role": "external_test_only",
        "purpose": "self-match integration smoke test only; never a model score or tuning signal",
        "coco": coco_result,
        "trackeval": trackeval_result,
    }
    output_path = (project_dir / args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Evaluator smoke test passed; report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
