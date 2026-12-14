# Tracking benchmark

The benchmark replays the selected detector cache at 10 FPS and reports agreement
with reviewed25 pseudo-identities. Install the project's annotation environment
and use the pinned TrackEval checkout listed in README.md.

From the repository root in PowerShell:

```powershell
$python = "$env:LOCALAPPDATA/CampusFlow-Annotation/Scripts/python.exe"
& $python scripts/benchmark_tracking.py --cache reports/reproduce_detect/detect_final --trackeval "$env:LOCALAPPDATA/CampusFlow-TrackEval" --output reports/tracking/baselines
$trackeval = "$env:LOCALAPPDATA/CampusFlow-TrackEval"
& $python scripts/report_tracking_benchmark.py reports/tracking/baselines --examples --trackeval $trackeval
& $python scripts/audit_tracking_gaps.py reports/tracking/baselines
& $python scripts/benchmark_offline_tracking.py reports/tracking/baselines reports/tracking/offline_motion --trackeval $trackeval
& $python scripts/compare_tracking_results.py reports/tracking/baselines reports/tracking/offline_motion --trackeval $trackeval
```

The cache is produced by REPRODUCE_DETECT.md. The baseline runner checks frame counts,
ROI and reference hashes and freezes prediction hashes before replay. Reuse the
same output directory to resume an interrupted run with identical inputs. The
metrics file for a clip is written after its track JSONL is finalized.

Every method retains the same detections. A missed track assignment receives a
unique negative ID for scoring. Each method sees boxes, scores and classes without
access to reference identities. The partial-ID benchmark excludes one prediction
per missing-ID reference box at IoU 0.50 after reserving matches to known IDs.
Raw identity counts include those predictions. Per-clip HOTA uses the pinned
TrackEval implementation. A null HOTA result signals that the dense matrix would
exceed the configured memory cap.

The VnTraffic pilot uses a single short external sequence and the existing 10 FPS
vehicle-only cache. It is suitable for screening gap stitching. A distinct
external validation sequence and independently verified CampusFlow identities are
required to establish generalization and absolute tracking quality respectively.

`FINAL_COMPARISON.json` ranks the sequential baselines by pooled IDF1. It includes
a matched comparison between ByteTrack and the vehicle-only offline variant.
The offline configuration uses a maximum of 10 intervening frames, midpoint
velocity projection, and a minimum IoU of 0.50. Bike annotations remain in the
source dataset. The tracker benchmark covers the other five classes.

To apply that same vehicle tracklet rule to the selected BoT-SORT baseline:

```powershell
& $python scripts/benchmark_offline_tracking.py reports/tracking/baselines reports/tracking/offline_botsort --baseline-method botsort --trackeval $trackeval
& $python scripts/compare_botsort_offline.py reports/tracking/baselines reports/tracking/offline_botsort --trackeval $trackeval
& $python scripts/audit_offline_tracking_merges.py reports/tracking --baseline-method botsort
```

## Run the selected tracker without a reference dataset

From the repository root, use the original image dimensions and the detector JSONL.
The command writes one JSONL row per video frame. Run it separately for each clip
so tracker state resets between clips.

```powershell
& $python scripts/track_campusflow_boxes.py reports/tracking/detect_final/hust_002.jsonl reports/tracking/hust_002_tracks.jsonl --width 1920 --height 1080
```

The selected settings are BoT-SORT with default thresholds, one tracker per
class, global motion compensation disabled for fixed cameras, and ReID disabled.
The CLI replay of HUST_002 matched its benchmark JSONL byte for byte.

For the full locked export, use the same detector cache and the dataset frame
directory. The batch runner validates both locks and the detector cache, reads
image dimensions from the first frame, and writes an export receipt with hashes.
Rerun with the same output directory to skip clips whose receipt still matches.

```powershell
& $python scripts/run_campusflow_tracking.py reports/tracking/detect_final data/final_v268_truck_bus_reviewed_25/frames reports/finetune_bdd_pilot/campusflow_test_lock.json reports/tracking/baselines/inputs.lock.json reports/tracking/selected_export
& $python scripts/verify_selected_tracking_export.py reports/tracking/selected_export reports/tracking/baselines reports/tracking/selected_export/EXPORT.json reports/tracking/selected_export/VERIFIED.json
```

The verification command compares each exported JSONL with its receipt and the
archived BoT-SORT output and checks the full 21,927-frame scope.

## Profile the locked CPU replay

Install `psutil` in the tracking environment and run from the repository root:

```powershell
& $python scripts/profile_campusflow_tracking.py reports/tracking/detect_final reports/tracking/baselines data/final_v268_truck_bus_reviewed_25/labels/roi reports/tracking/profile_botsort.json
```

The profiler verifies detector cache checksums and compares every replayed box
and ID against the archived output. The p50 and p95 values sum five class
tracker updates for each frame and exclude the first ten frames of each clip.
Cache parsing and full replay have separate timings. On Windows, the process
peak working set includes the loaded libraries, cached boxes, and verification.
The JSON updates after each verified clip.

## Verify the evaluator

```powershell
& $python scripts/verify_tracking_evaluator.py --trackeval "$env:LOCALAPPDATA/CampusFlow-TrackEval" --output reports/tracking/EVALUATOR_FIXTURES.json
```

The fixtures cover self-match, crossing IDs, missing detections, empty frames,
missing reference IDs, duplicate prediction IDs, and identity reuse across
clips. The script also checks all sparse HOTA fields against TrackEval on 100
seeded synthetic sequences.

## Check directional line counting

```powershell
& $python scripts/test_count_tracking_crossings.py
& $python scripts/count_tracking_crossings.py reports/tracking/baselines/botsort/hust_002.jsonl reports/tracking/hust_002_crossings_replay.csv --line 1100 650 1100 930 --margin 8 --max-gap 10
```

The seven controlled trajectories verify line jitter, both directions, a
turnaround before the crossing margin, the finite line segment, track gaps,
unassigned boxes, and separate identities. The HUST_002 replay produces 57
events. The clip has no reviewed crossing-event reference.
