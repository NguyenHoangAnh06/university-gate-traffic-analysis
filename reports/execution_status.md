# Execution status

## Prepared

- P0 inventory, raw-video hashes, presentation-time mappings, visual survey, five-class draft guideline, and five-site pilot selection.
- Five 25-second pilot clips (250 frames each) and source-frame mappings; 26,667 full-video candidate mappings at provisional 10 FPS.
- Isolated annotation runtime is installed at `%LOCALAPPDATA%\CampusFlow-Annotation`: Python 3.11.9, PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, Ultralytics 8.4.211, CUDA available on the RTX 4050 Laptop GPU.
- CVAT Community is checked out at `v2.83.0` (`678221a53665cded90e20822ba50704fd21e44ca`) under `%LOCALAPPDATA%\CampusFlow-CVAT`.
- TrackEval is checked out and pinned at `12c8791b303e0a0b50f753af204249e622d0281a` under `%LOCALAPPDATA%\CampusFlow-TrackEval`.
- Evaluation dependency pins use NumPy 1.23.5 and SciPy 1.11.4 because this TrackEval commit still uses NumPy aliases removed in later releases.
- `scripts/cvat_start.ps1` checks VT-x, starts Docker Desktop, and starts the pinned CVAT compose stack.
- `scripts/cvat_setup_pilot.py` creates the blind five-class project and uploads all five indexed pilot videos as 250-frame tasks.
- CVAT video-export importer, GT integrity validator, COCO/MOT exporter, and stratified audit-sample planner are prepared.
- `scripts/11_evaluator_smoke_test.py` requires verified GT and exercises pycocotools plus TrackEval using temporary self-match predictions.
- YOLO and BoT-SORT/ByteTrack proposal runners plus detector/tracker disagreement flags are prepared in `scripts/02_yolo_candidates.py`, `scripts/03_tracker_baselines.py`, and `scripts/05_fuse_and_flag.py`; these official workflow runners refuse to run before verified pilot GT. Full-video runners require an explicit sampling FPS and a frame-map label that matches that FPS.
- A separate pre-Gold draft run used pretrained `yolo11n.pt` on only the five prepared pilot clips: 1,250 mapped frames and 56,385 detection proposals. Files are in `predictions/draft_yolo_pilot/draft-yolo11n-pilot-20261116/`; they are `auto_candidate`, have no track IDs, are not GT, and must remain hidden from blind Gold annotators.
- `scripts/10_annotation_audit.py` prepares a per-segment random sample with extra coverage for empty frames, observed classes, difficult labels, and severe issues. `scripts/13_annotation_quality_report.py` summarizes independent reannotation measurements after the sample is completed.
- `scripts/12_evaluate_flow_events.py` supports multiple lines per video, checks optional ROI polygon geometry and requires a per-line signoff for the entire video duration, including explicit confirmation when a line has zero events. Count MAE covers every reviewed time bin × verified line × project class × direction, including zero-zero bins.
- The CVAT audit schema records annotator, reviewer, CVAT version, all frames reviewed, empty frames reviewed, severe issue closure, and raw export checksum; the verified-GT gate checks these values.
- COCO/MOT exports read pilot sampling FPS from each row in `data/gold_segments.csv`; the provisional pilot rate is not represented as a frozen final benchmark rate.
- `reports/pilot_results.md` is the workflow comparison template; `scripts/14_freeze_gt_release.py` checks source hashes, Gold/flow/audit/smoke gates, frozen FPS, and packages a versioned release with artifact checksums.
- MOT exporter provides a combined multiclass format and classwise TrackEval inputs. Each project class is mapped to TrackEval pedestrian ID 1; ignored objects are mapped to the backend's distractor ID 8.
- COCO export marks reviewed ignore objects with `ignore=1` and `iscrowd=1`, matching pycocotools' ignore behavior.
- A user-requested, separate pre-Gold visual overview has now run across all 13 source videos: 2,673 samples at 1 FPS, using `yolo11n.pt` at 640px with YOLO-only, YOLO+BoT-SORT, and YOLO+ByteTrack outputs. Details and the review gallery are in `reports/full_video_pseudo_label_overview.md`. These outputs are unverified review suggestions, not GT; this is not a blind Gold pass and nothing from it has been imported into CVAT.

## CVAT runtime and active review scope

- CVAT 2.83.0 is running locally at http://localhost:8080. Project 1 contains the original five 25-second pilot tasks and a scoped review task.
- The active CVAT annotation scope remains one feasible segment: `ptit_001`, frames 0?99 at 10 FPS (10 seconds), source interval 199659?209659 ms. The separate full-video 1 FPS survey is only for rough review and does not change this CVAT scope.
- Active task 6 is `ptit_001_10s_draft_review`; job 6 covers exactly frames 0?99 and is available at http://localhost:8080/tasks/6/jobs/6. Jobs 7?8 cover frames 100?249 and are outside the active scope.
- The active job currently has five draft tracks (3 pedestrians, 1 bus, 1 later pedestrian) and ten frame-0 shapes (6 motorcycles, 3 cars, 1 uncertain pedestrian). All annotations remain pending user review; the segment still has missing-object and frame-by-frame QA work.
- Task 5 has been renamed `ptit_001_pilot_25s_scratch` and preserves the earlier seed pass. The other site tasks remain unannotated and are not in the narrowed active scope.
- No full-video YOLO/tracker proposals have been imported into the active task. The separate review gallery is available to the user; all 13 raw videos remain external-test-only, and their labels/statistics may not train/fine-tune the research model, select its checkpoint, tune thresholds, or be reported as verified GT.

## Remaining scoped gates

- Complete box/class/track annotations for every object in all 100 selected frames, including missed motorcycles, cars, pedestrians, and empty-frame checks.
- User review and sign-off in CVAT; then independent audit/quality report for the scoped segment.
- Freeze scope and settings, prepare any permitted annotation-workflow proposals separately, and complete the selected segment's flow-event review if it is used for counting.
- Export canonical/COCO/MOT labels, run the evaluator smoke check after verified labels exist, and package checksummed pilot artifacts. A 10-second pilot release would not represent the full 13-video external test set.
