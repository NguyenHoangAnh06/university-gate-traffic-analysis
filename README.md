# CampusFlow-MOT

## Selected detection configuration

The CampusFlow benchmark selection is YOLO26x V2 with corner filtering and truck trajectory confidence. It reached 85.065% micro-F1 and 39.176% truck F1 at IoU 0.50 on 11 clips. The corner rule was motivated by errors observed on this benchmark. See [the recorded metrics](reports/finetune_bdd_pilot/micro_f1/v2/DETECT_FINAL.md) and [the reproduction guide](REPRODUCE_DETECT.md).

## Dataset scope

The 13 self-recorded videos in the workspace-level `Video di quay/` directory are reserved as an **external test set**. Do not use their frames, labels, tracks, or counts to train/fine-tune research models, choose checkpoints, or tune thresholds. The inventory scripts read the source videos without modifying them.

## Current reviewed benchmark labels

Use [the reviewed v268 release](data/final_v268_truck_bus_reviewed_25/README.md) for the 11-video ROI benchmark. It contains 915 truck and 954 bus boxes, with full-frame JSONL, ROI JSONL, YOLO and MOT exports. The release includes its review queue. Historical benchmark reports cite the release used at the time.

## Current preparation outputs

- `data/manifest.csv`: file hashes, stream metadata, visual survey fields, and source paths relative to the workspace root.
- `data/frame_mapping/`: one CSV per video mapping presentation-order frame indices to source PTS and canonical frame indices.
- `data/frame_mapping_sampled/candidate/`: deterministic full-video 10-FPS candidate mapping (26,667 sampled frames total); it remains provisional until the pilot confirms the benchmark rate.
- `data/gold_segments.csv`: reproducible five-site pilot selection, 25 seconds per site at a **candidate** 10 FPS.
- `data/gold_frame_mapping.csv`: maps each 10-FPS pilot frame back to its source frame index and PTS.
- `reports/contact_sheets/`: 12 evenly spaced frames for each video, plus `index.csv` with sample times.
- `reports/previews/`: 15-second preview clips. HDR sources are tone-mapped to BT.709 for viewing; source videos remain unchanged.
- `review/cvat_import/`: five H.264 pilot clips in CVAT-compatible MP4 form, plus an import index.
- `scripts/cvat_start.ps1` and `scripts/cvat_setup_pilot.py`: start local CVAT and create the blind five-task pilot after WSL2 is available.
- `scripts/07_import_cvat_review.py`, `scripts/08_validate_gt.py`, and `scripts/09_export_coco_mot.py`: import CVAT exports, enforce source/annotation/audit checks, and export COCO plus MOT views.
- `scripts/11_evaluator_smoke_test.py`: after verified GT and TrackEval are available, run COCO and classwise TrackEval self-match smoke checks. These scores are integration checks only.
- `scripts/14_freeze_gt_release.py`: after the pilot comparison, blind audit, evaluator smoke, full-video flow review, and frozen FPS gates pass, package a checksum-listed release under `gt/releases/v<version>/`.
- `scripts/02_yolo_candidates.py`, `scripts/03_tracker_baselines.py`, and `scripts/05_fuse_and_flag.py`: produce detector/tracker proposals and review flags only after the blind pilot passes the verified-GT gate. They never write GT.
- `scripts/10_annotation_audit.py` and `scripts/13_annotation_quality_report.py`: prepare a stratified blind reannotation sample and report independently recorded audit measurements.
- `scripts/12_evaluate_flow_events.py`: validate reviewer-verified count lines, full-video review coverage, events, and evaluate independent traffic-flow event predictions.
- `review/FLOW_ANNOTATION_GUIDE.md` and `review/flow_review_log.csv`: instructions and per-line signoff for full-duration flow review, including videos with zero events.
- `reports/visual_observations.csv` and `reports/dataset_audit.md`: preliminary visual survey, not ground truth.
- `annotation_guideline.md` and `configs/classes.yaml`: draft annotation policy and five-class mapping.

## Rebuild the inventory and visual previews

Requires Python 3 and FFmpeg (`ffprobe` and `ffmpeg`). From this directory, run:

```powershell
python scripts/00_inventory.py --ffprobe C:\path\to\ffprobe.exe --ffmpeg C:\path\to\ffmpeg.exe --visuals
```

The script writes derived outputs under `data/` and `reports/`; it does not copy or rewrite the source videos. Keep the selected benchmark FPS and annotation-model settings provisional until the pilot is reviewed.

Create the provisional full-video sampling map with:

```powershell
python scripts/01_extract_and_map_frames.py --fps 10 --label candidate
```

Each sampled timestamp maps to the first source frame at or after that time. The mapping is reversible through `source_frame_idx` and `source_pts_ms`; it does not transcode or modify the original videos.

## Annotation model runtime

The isolated annotation environment is installed at `%LOCALAPPDATA%\CampusFlow-Annotation` with Python 3.11.9, PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, Ultralytics 8.4.211, and CUDA access to the NVIDIA GeForce RTX 4050 Laptop GPU. `requirements-annotation.txt` pins NumPy/SciPy to versions compatible with the pinned TrackEval source.

A separate pre-Gold draft run is available at `predictions/draft_yolo_pilot/draft-yolo11n-pilot-20261116/`: pretrained YOLO11n produced 56,385 detection suggestions over the five 250-frame pilot clips. These JSONL records are unverified `auto_candidate` boxes with no track IDs; they are not Ground Truth. Keep them out of the blind CVAT annotation pass. The standard YOLO/tracker workflow runners remain gated until verified Gold labels exist.

The local CVAT source checkout is pinned to release `v2.83.0` under `%LOCALAPPDATA%\CampusFlow-CVAT`. TrackEval is checked out at commit `12c8791b303e0a0b50f753af204249e622d0281a` under `%LOCALAPPDATA%\CampusFlow-TrackEval`. The five blind pilot clips, class/attribute schema, and task-creation script are ready. WSL2/Docker cannot start until Intel VT-x is enabled in BIOS and Windows is restarted.

After that reboot, start CVAT from PowerShell in this project directory:

```powershell
.\scripts\cvat_start.ps1
```

Create the local CVAT administrator once with `docker exec -it cvat_server bash -ic "python3 ~/manage.py createsuperuser"`, then run `python scripts/cvat_setup_pilot.py --username <username>` in the annotation Python environment. The setup script creates the blind project and five 250-frame tasks from `review/cvat_import/index.csv`; it asks for the local CVAT password without saving it. Annotate manually in CVAT and follow `review/cvat_import/README.md`.

After the pilot exports are reviewed and recorded in `review/audit_log.csv`, run `python scripts/07_import_cvat_review.py`, `python scripts/08_validate_gt.py --require-verified --check-images`, and `python scripts/09_export_coco_mot.py`. The exporter reads the per-segment sampling FPS from `data/gold_segments.csv`; the pilot FPS is not mislabeled as the final benchmark FPS. For the independent audit, run `python scripts/10_annotation_audit.py`; give the reviewer only `review/audit_sample_plan.csv` and keep `review/audit_sample_key.csv` private until blind reannotation is complete. Then run `python scripts/13_annotation_quality_report.py`. For the evaluator smoke gate, run `python scripts/11_evaluator_smoke_test.py --trackeval-root "$env:LOCALAPPDATA\CampusFlow-TrackEval"`.

Record the blinded detector/tracker workflow comparison and annotation time in `reports/pilot_results.md`. After full-video flow review passes `python scripts/12_evaluate_flow_events.py --validate-only`, freeze the chosen FPS in `configs/evaluation.yaml`, regenerate/verify any frame maps if the chosen rate changed, and only then run `python scripts/14_freeze_gt_release.py --version 1.0.0`.

Proposal runs require a local checkpoint file and a unique `--run-id`; for example, run `scripts/02_yolo_candidates.py --scope pilot` and `scripts/03_tracker_baselines.py --scope pilot --tracker botsort` only after the verified-GT gate passes. Full-video proposals also require explicit `--fps` and `--mapping-label`; the selected frame map must match both. Use outputs as review suggestions, never as approved labels or model-training data. Flow evaluation remains gated until all 13 ROIs and reference events are reviewer-verified.

## Next phase

P1 is to import the five pilot clips into CVAT and create blind human Gold labels before viewing model proposals. Then compare the candidate detector/tracker/SAM2 workflows against those labels. Freeze the final benchmark FPS and annotation configuration only after that pilot.

## Demo và kết quả CampusFlow

- [Ứng dụng demo](demo/README.md)
- [Tái lập detection](REPRODUCE_DETECT.md) và [tracking](REPRODUCE_TRACKING.md)
- [Báo cáo tracking](reports/tracking/RESULTS.md) và [kết quả theo clip](reports/tracking/metrics_by_clip.csv)
- [AP detector cuối](reports/tracking/detect_final/final_retained_ap.json) và [thời gian đo đầu-cuối](reports/tracking/end_to_end_replay/TIMING.json)
- [Box detector cuối](reports/tracking/detect_final) và [track BoT-SORT](reports/tracking/baselines/botsort)

Ảnh và video nguồn, checkpoint, nhãn đầy đủ và cache trung gian cần được cung cấp
riêng. Các bảng điểm và JSONL đầu ra cuối được lưu trong repo.
