# NEU_001 resolution pilot

The pilot scores all 1,809 frames against the reviewed25 ROI reference. It compares person and motorcycle only. Reference box areas are measured at source resolution, with small below 32² pixels and large at or above 96² pixels. Matching is class-aware, one-to-one and uses IoU 0.50.

Use the `full640` rows as the matched control for `full960`. Both use the same model, selected COCO classes, score floor, output cap, built-in postprocessing and per-class supplemental NMS. `saved640` is the historical prediction set and its seconds column is rescoring time, not inference. For new variants the seconds column includes inference, decoding, JSONL output and scoring.

`tiles640` runs four crops per frame. Each crop spans 60% of the original width and height. Crop detections are mapped into original image coordinates and combined before supplemental NMS. The per-model class thresholds were selected on reviewed25, which includes NEU_001. Treat this as an exploratory comparison on one night video.
