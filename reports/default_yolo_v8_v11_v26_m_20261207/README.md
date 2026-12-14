# Default pretrained YOLO baseline on final_v268

This is a full-frame inference comparison of same-scale COCO-pretrained YOLOv8m, YOLO11m, and YOLO26m on all 21,927 frames in the 11-video `final_v268` snapshot. Predictions and reference labels are filtered by box-center membership in the same saved ROI. The reference is the V268 pseudo-label plus editor draft, not independent ground truth; these scores measure agreement with that reference only.

Inference uses imgsz 640, score floor 0.001 (so AP has a broad confidence range), NMS IoU 0.70, max_det 300, batch 4, CUDA FP32. Micro precision/recall/F1 use the default operating confidence 0.25 and IoU matching threshold 0.50. AP50 and mAP50:95 use the stored score range from 0.001 and 101-point interpolated precision; mAP averages the six current classes.

Files: `summary.csv`, `metrics.json`, and `per_class/*.csv`; per-frame raw detection outputs are under `predictions/default_yolo_v8_v11_v26_m_20261207/`.
