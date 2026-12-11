#!/usr/bin/env python3
"""Validate and package a versioned external-test GT release."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def require_files(project_dir: Path, required: list[str]) -> None:
    missing = [str(project_dir / relative) for relative in required if not (project_dir / relative).exists()]
    if missing:
        raise RuntimeError("Release artifacts are missing:\n" + "\n".join(missing))


def run_gate(project_dir: Path, script: str, *arguments: str) -> None:
    result = subprocess.run(
        [sys.executable, str(project_dir / "scripts" / script), *arguments],
        cwd=project_dir,
        text=True,
        capture_output=True,
    )
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    if result.returncode:
        raise RuntimeError(f"Release gate failed: {script}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="Semantic version without the v prefix, e.g. 1.0.0")
    args = parser.parse_args()
    if not re.fullmatch(r"\d+\.\d+\.\d+", args.version):
        parser.error("--version must be semantic version form MAJOR.MINOR.PATCH")

    project_dir = Path(__file__).resolve().parents[1]
    release_parent = project_dir / "gt/releases"
    release_parent.mkdir(parents=True, exist_ok=True)
    release_root = release_parent / f"v{args.version}"
    if release_root.exists():
        raise SystemExit(f"Refusing to replace an existing frozen release: {release_root}")

    try:
        run_gate(project_dir, "08_validate_gt.py", "--require-verified", "--check-images")
        run_gate(project_dir, "12_evaluate_flow_events.py", "--validate-only")
        required = [
            "gt/canonical_annotations.jsonl",
            "gt/frames.jsonl",
            "gt/images",
            "gt/coco_detection.json",
            "gt/mot_multiclass",
            "gt/mot_trackeval_by_class",
            "gt/flow_events.csv",
            "review/cvat_exports/gold_pilot_raw",
            "review/audit_sample_plan.csv",
            "review/audit_sample_key.csv",
            "review/flow_rois.csv",
            "review/flow_review_log.csv",
            "reports/annotation_quality_report.md",
            "reports/pilot_results.md",
            "reports/export_consistency.md",
            "reports/evaluator_smoke.json",
        ]
        require_files(project_dir, required)

        qa_text = (project_dir / "reports/annotation_quality_report.md").read_text(encoding="utf-8")
        if "Status: **COMPLETE**" not in qa_text or "Open severe/critical issues: 0" not in qa_text:
            raise RuntimeError("Annotation quality report is incomplete or still has severe/critical issues")
        pilot_text = (project_dir / "reports/pilot_results.md").read_text(encoding="utf-8")
        if "Status: **COMPLETE**" not in pilot_text:
            raise RuntimeError("Pilot workflow comparison report is incomplete")
        smoke = json.loads((project_dir / "reports/evaluator_smoke.json").read_text(encoding="utf-8"))
        if (
            smoke.get("status") != "passed"
            or smoke.get("ground_truth_role") != "external_test_only"
            or smoke.get("coco", {}).get("status") != "passed"
            or smoke.get("trackeval", {}).get("status") != "passed"
        ):
            raise RuntimeError("COCO/TrackEval evaluator smoke report is not a passing external-test self-match")

        manifest_path = project_dir / "data/manifest.csv"
        source_manifest = read_csv(manifest_path)
        if len(source_manifest) != 13 or len({row["video_id"] for row in source_manifest}) != 13:
            raise RuntimeError("Source manifest must contain exactly 13 unique test-only videos")
        workspace_root = project_dir.parent
        source_hashes = []
        for row in source_manifest:
            source_path = workspace_root / row["source_path"]
            if not source_path.is_file():
                raise RuntimeError(f"Missing original source video: {source_path}")
            actual_hash = sha256(source_path)
            actual_size = source_path.stat().st_size
            if actual_hash != row["source_sha256"] or actual_size != int(row["source_size_bytes"]):
                raise RuntimeError(f"Source file checksum or size changed: {row['video_id']}")
            source_hashes.append(
                {
                    "video_id": row["video_id"],
                    "site_id": row["site_id"],
                    "source_path": row["source_path"],
                    "sha256": actual_hash,
                    "size_bytes": actual_size,
                }
            )

        segments = read_csv(project_dir / "data/gold_segments.csv")
        manifest_by_video = {row["video_id"]: row for row in source_manifest}
        segment_sites = {manifest_by_video[row["video_id"]]["site_id"] for row in segments}
        if len(segments) != 5 or len(segment_sites) != 5:
            raise RuntimeError("Gold scope must contain five pilot segments across all five sites")
        sampling_fps = {row["segment_id"]: float(row["benchmark_fps"]) for row in segments}
        evaluation_config = (project_dir / "configs/evaluation.yaml").read_text(encoding="utf-8")
        fps_match = re.search(r"^\s+benchmark_fps:\s*([^\s#]+)", evaluation_config, re.MULTILINE)
        if not fps_match or fps_match.group(1).lower() == "null":
            raise RuntimeError("Freeze configs/evaluation.yaml benchmark_fps after the pilot before release")
        frozen_fps = float(fps_match.group(1))
        if not math.isfinite(frozen_fps) or frozen_fps <= 0 or any(
            not math.isclose(fps, frozen_fps, rel_tol=0.0, abs_tol=1e-9)
            for fps in sampling_fps.values()
        ):
            raise RuntimeError("Frozen benchmark_fps must match every Gold segment frame map")

        annotations = read_jsonl(project_dir / "gt/canonical_annotations.jsonl")
        frames = read_jsonl(project_dir / "gt/frames.jsonl")
        flow_events = read_csv(project_dir / "gt/flow_events.csv")
        class_counts: Counter[str] = Counter()
        track_keys: set[tuple[str, int]] = set()
        ignored_count = 0
        for annotation in annotations:
            class_counts[str(annotation["class_id"])] += 1
            track_keys.add((str(annotation["segment_id"]), int(annotation["track_id"])))
            if annotation.get("ignore") or annotation.get("annotation_status") == "ignored":
                ignored_count += 1

        try:
            trackeval_root = Path(smoke["trackeval"]["trackeval_root"])
            revision = subprocess.run(
                ["git", "-C", str(trackeval_root), "rev-parse", "HEAD"],
                text=True,
                capture_output=True,
                check=True,
            ).stdout.strip()
        except (KeyError, OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError("Could not verify the pinned TrackEval source revision") from exc

        audit_rows = read_csv(project_dir / "review/audit_log.csv")
        cvat_versions = sorted(
            {row["cvat_version"] for row in audit_rows if row.get("action") == "gold_verified" and row.get("cvat_version")}
        )
        if not cvat_versions:
            raise RuntimeError("Audit log has no recorded CVAT version")

        proposal_runs = []
        for run_manifest in sorted((project_dir / "predictions").glob("**/run.json")):
            metadata = json.loads(run_manifest.read_text(encoding="utf-8"))
            if metadata.get("status") == "complete":
                if metadata.get("data_role") != "external_test_only":
                    raise RuntimeError(f"Proposal run lacks external-test-only guard: {run_manifest}")
                proposal_runs.append(
                    {
                        "path": run_manifest.relative_to(project_dir).as_posix(),
                        "manifest_sha256": sha256(run_manifest),
                        "run_id": metadata.get("run_id"),
                        "scope": metadata.get("scope"),
                        "weights_sha256": metadata.get("weights_sha256"),
                        "tracker": metadata.get("tracker"),
                        "ultralytics_version": metadata.get("ultralytics_version"),
                    }
                )

        copies = [
            "gt/canonical_annotations.jsonl",
            "gt/frames.jsonl",
            "gt/images",
            "gt/coco_detection.json",
            "gt/mot_multiclass",
            "gt/mot_trackeval_by_class",
            "gt/flow_events.csv",
            "configs/classes.yaml",
            "configs/annotation.yaml",
            "configs/evaluation.yaml",
            "README.md",
            "annotation_guideline.md",
            "data/manifest.csv",
            "data/frame_mapping",
            "data/gold_segments.csv",
            "data/gold_frame_mapping.csv",
            "review/audit_log.csv",
            "review/review_issues.csv",
            "review/cvat_exports/gold_pilot_raw",
            "review/flow_rois.csv",
            "review/flow_review_log.csv",
            "review/audit_sample_plan.csv",
            "review/FLOW_ANNOTATION_GUIDE.md",
            "reports/annotation_quality_report.md",
            "reports/pilot_results.md",
            "reports/export_consistency.md",
            "reports/evaluator_smoke.json",
            "requirements-annotation.txt",
            "scripts",
        ]

        stage = Path(tempfile.mkdtemp(prefix=f".v{args.version}.staging-", dir=release_parent))
        for relative in copies:
            source = project_dir / relative
            destination = stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, destination)
            else:
                shutil.copy2(source, destination)

        (stage / "RELEASE_NOTES.md").write_text(
            "# CampusFlow-MOT ground-truth release\n\n"
            f"- Release: `gt-v{args.version}`\n"
            "- Data role: external test only. The 13 self-recorded videos and all labels/counts derived from them are forbidden for research-model training, fine-tuning, checkpoint selection, and threshold tuning.\n"
            "- Detection/tracking scope: five blind human-verified continuous pilot segments; see the manifest for exact FPS and source mapping.\n"
            "- Traffic-flow scope: full-duration human-verified crossing events for all 13 videos.\n"
            "- COCO, multiclass MOT, classwise TrackEval, canonical JSONL, images, and flow-event outputs are checksum-listed in `RELEASE_MANIFEST.json`.\n"
            "- COCO/TrackEval self-match smoke results are integration evidence only; they are not research model scores.\n",
            encoding="utf-8",
        )
        release_files = {
            path.relative_to(stage).as_posix(): {
                "sha256": sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in sorted(stage.rglob("*"))
            if path.is_file()
        }
        release_manifest = {
            "release_id": f"CampusFlow-MOT-gt-v{args.version}",
            "status": "frozen",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "data_role": "external_test_only",
            "research_model_training_finetuning_checkpoint_selection_threshold_tuning_allowed": False,
            "scope": {
                "object_detection_tracking": "all frames in the five human-verified Gold pilot segments only",
                "frozen_benchmark_fps": frozen_fps,
                "pilot_sampling_fps_by_segment": sampling_fps,
                "traffic_flow": "full-duration human-verified crossing events for all 13 source videos and verified lines",
            },
            "source_videos": source_hashes,
            "gold_segments": segments,
            "statistics": {
                "gold_frames": len(frames),
                "frame_level_annotations": len(annotations),
                "unique_tracks": len(track_keys),
                "ignored_annotation_rows": ignored_count,
                "flow_events": len(flow_events),
                "annotation_rows_by_project_class_id": dict(sorted(class_counts.items())),
            },
            "tools": {
                "cvat_versions": cvat_versions,
                "trackeval_commit": revision,
                "evaluator_smoke": "self-match integration check only; not model results",
                "annotation_guideline": "annotation_guideline.md",
            },
            "audit": {
                "quality_report": "reports/annotation_quality_report.md",
                "flow_review_log": "review/flow_review_log.csv",
                "private_audit_key_sha256": sha256(project_dir / "review/audit_sample_key.csv"),
            },
            "proposal_runs": proposal_runs,
            "artifacts": release_files,
        }
        (stage / "RELEASE_MANIFEST.json").write_text(
            json.dumps(release_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        manifest_hash = sha256(stage / "RELEASE_MANIFEST.json")
        (stage / "RELEASE_MANIFEST.sha256").write_text(
            f"{manifest_hash}  RELEASE_MANIFEST.json\n",
            encoding="ascii",
        )
        os.replace(stage, release_root)
        print(f"Frozen external-test GT release: {release_root}")
        print(f"Manifest SHA256: {manifest_hash}")
        return 0
    except Exception as exc:
        print(f"Release freeze failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
