# Reproduce the selected CampusFlow detector

The benchmark pipeline starts at COCO-pretrained YOLO26m and ends at YOLO26x V2 with offline truck post-processing. It uses the original weights for both checkpoints. The reported scores are computed at matching IoU 0.50 from 21,927 frames across 11 clips.

## Local inputs

- Place the identical reviewed25 release under `data/final_v268_truck_bus_reviewed_25`. The launcher checks the versioned benchmark lock, ROI, frame indices and labels. Data and weights are supplied separately.
- Provide `yolo26m.pt` and `yolo26x.pt`. The launcher verifies both SHA-256 hashes before running.
- Use a Python 3.11 CUDA environment with Ultralytics, PyTorch, OpenCV, NumPy, SciPy and Pillow. The original GPU run used Ultralytics 8.4.215, PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121 and NumPy 2.4.6. See [the runtime record](reports/finetune_bdd_pilot/micro_f1/campusflow_next/source_transfer/environment_verification.json).

## Run the complete sequence

From the repository root in PowerShell:

```powershell
.\scripts\reproduce_campusflow_detect.ps1 -Python 'C:\path\to\python.exe' `
  -Yolo26m '..\yolo26m.pt' -Yolo26x '..\yolo26x.pt' `
  -OutputDir 'reports/reproduce_detect'
```

The launcher verifies the benchmark, then runs YOLO26m 960, the D1 crop-only supplement, D1 1280, YOLO26x 1536, the final classwise NMS comparison, full/crop confidence calibration, V2 context filtering, and the final truck post-processing. The calibration stage replays frozen thresholds. It does not tune on the benchmark. The D1 960 metrics file includes both the A0 operating point and the D1 operating point.

For V2 and the final detector only, add `-FinalOnly`. To apply the final post-processing to an existing exact V2 run without redoing GPU inference:

```powershell
python scripts/apply_campusflow_detect_final.py <v2-prediction-directory> <new-output-directory>
```

## Outputs and verification

Each inference stage records frame predictions and metrics. Final predictions and scores are in `detect_final/` under the selected output path. Each final per-frame JSONL row contains the retained V2 boxes and the truck boxes selected using the frozen corner and track rules. The exporter verifies the benchmark and source V2 hashes and writes aggregate, per-class and per-clip results. Expect 940,813 TP, 125,206 FP and 205,145 FN if the frozen inference outputs match.
