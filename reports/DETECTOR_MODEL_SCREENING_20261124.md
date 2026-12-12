# Detector screening — 24 Nov 2026

## Scope

This run compares pretrained detector proposals only. It does not create hand labels, ground truth, track IDs, or CVAT imports. The 13 videos remain test-only; none were used to train or fine-tune weights.

## Compared on the same sample

- 104 existing frames: 8 from each of the 13 videos.
- Full-frame inference at 1280, confidence 0.10, maximum 600 detections.
- YOLO26x uses its COCO classes for person, bicycle, car, motorcycle, bus, and truck.
- YOLOE-26x uses text prompts for those same six classes.
- No tracker or post-filter was applied.

## Counts observed

| Class | YOLO26x · 1280 | YOLOE-26x · 1280 |
|---|---:|---:|
| Person | 3,309 | 4,207 |
| Motorcycle | 2,391 | 2,364 |
| Car | 506 | 455 |
| Bicycle | 94 | 131 |
| Bus | 21 | 39 |
| Truck | 47 | 49 |

There were 5,424 same-class box pairs with IoU ≥ 0.50 across the sample. This is model agreement only, not precision, recall, or correctness: there is no ground truth to compare against. YOLOE proposes many more person boxes, but nearly the same number of motorcycles. The direction also varies by camera: YOLOE proposes more boxes in some dense NEU frames and fewer in the PTIT samples. Counts alone cannot determine which boxes are true.

## Resolution and crops

On one difficult HUST frame at confidence 0.10, YOLO26x returned 41 boxes at 640 and 51 at 1280. YOLOE-26x returned 36 at 640 and 49 at 1280. Higher resolution is the stronger starting point for small distant objects on this footage.

A four-tile YOLO26x trial on that same frame produced 77 raw tile detections and 61 after class-wise duplicate suppression, compared with 51 for full-frame 1280. The tiles exposed extra candidates, but also visible overlaps and questionable detections, so this trial is not enough to adopt tiling across all videos.

## Current recommendation

Use **YOLO26x at 1280 as the primary detector candidate** for the next proposal run. Keep **YOLOE-26x as a separate comparison/supplement**, especially where a frame looks under-detected. Do not merge the two outputs automatically yet: the extra YOLOE boxes may improve recall, but the available sample cannot show how many are false positives.

This is a practical choice for proposal generation, not a claim that YOLO26x is objectively the most accurate model on these videos. A ground-truth benchmark would be needed to establish that.

## Research notes

Ultralytics currently describes YOLO26 as its latest released model family and recommends it for new projects. YOLOE is the promptable/open-vocabulary alternative for naming classes at inference time. See the [YOLO26 documentation](https://docs.ultralytics.com/models/yolo26/), [supported models overview](https://docs.ultralytics.com/models), and [YOLOE documentation](https://docs.ultralytics.com/models/yoloe).

## Artifacts

- Interactive side-by-side image/box viewer: `review/model_detector_comparison/yolo26x_yoloe26x_1280_20261124/index.html`
- Raw detections by frame: `review/model_detector_comparison/yolo26x_yoloe26x_1280_20261124/predictions.json`
- Aggregate counts and per-frame totals: `review/model_detector_comparison/yolo26x_yoloe26x_1280_20261124/summary.json`
- Reproducible comparison script: `scripts/compare_detectors_sampled.py`
