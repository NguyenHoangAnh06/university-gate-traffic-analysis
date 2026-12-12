# Micro F1 plan execution

| Stage | Evidence | Remaining work |
|---|---|---|
| E0 candidate audit | On 936 R-LiViT frames, measured candidate recall ceilings across three locations. On 512 BDD Dark frames, the IoU .50 ceiling at floor .01 was 6,220 before crop filters, 6,215 after filters and 6,185 after merge, out of 7,620 references. | The 180 capped full-frame outputs retained a lowest score below .006. None of the 1,536 crops reached the cap. See the [direct filter audit](next_e6/bdd_original_26x/crop_filter_audit.json). |
| E1 scoring | Exact shared and per-class thresholds reached 61.30% and 61.61%. With final NMS held fixed, source logistic reached 62.71%, fixed source thresholds reached 63.40%, and the shared 0.25 baseline reached 59.19% on the same 936 dev frames. | Retain fixed source thresholds for the CampusFlow transfer already in progress. |
| E2 merge | Hard suppression IoU grid, weighted coordinate fusion, linear full/crop Soft-NMS, and three supplemental detector comparisons. Crop NMS with 6 or 12 pixel interior priority tied the unmodified 63.00% BDD Dark micro F1. | Keep current merge. See the [crop-margin comparison](next_e6/bdd_original_26x/crop_margin_scores.json). |
| E3 scale and crop | At the frozen 0.10/0.50 policy, 1600 scored 61.67% versus 62.44% at 1536. On identical dev road ROIs, road coverage raised D1 1280 F1 by 1.25/1.27 pp at 20/35% overlap. On YOLO26x 1536 with frozen thresholds, fixed 25% scored 71.53%; ROI coverage scored 71.49%. | Retain 1536, fixed band, 25% overlap, area cap and crop-edge filter. [Scale comparison](next_e3/full1600_26x/paired_frozen_source_scores.json) and [ROI comparison](next_e3/roi_coverage/yolo26x_frozen_roi_comparison.json). |
| E4 detector | YOLO26x and D-FINE X scored on the same frames. On 936 paired frames at confidence 0.25, YOLO26l scored 55.75% versus 58.96% for YOLO26x. L-only recovered 372 references and X-only recovered 891. Source-threshold X scored 63.40% versus 63.39% with L supplements in camera holdouts. | Retain X alone. [Complementarity](next_e4/yolo26l_1536/model_complementarity.csv) and [ensemble score](next_e4/yolo26l_1536/ensemble_source_holdout.json). |
| E5 time | Tested candidate confirmation at 10 FPS on 167 VnTraffic frames (vehicle-only) and 300 HELMET frames (motorcycle plus occupants). At confidence 0.25, best confirmation variants scored 75.39% versus 75.59% on VnTraffic and 40.16% versus 40.31% on HELMET. Best separate 1–2 frame gap interpolation scored 75.36% and 40.19%. | Retain frame-by-frame detection. A multicamera dataset with CampusFlow-compatible labels is still needed for matching-domain confirmation. |
| E6 night | On 564 R-LiViT frames, original 57.63%, gamma 0.70 55.98%, gamma 0.85 57.22%, CLAHE 57.08%. On 512 paired BDD Dark frames, original 62.73% and CLAHE 61.67%. | Keep original images for the benchmark pipeline. The tested preprocessing did not clear the gate for brightness routing. |
| E7/E8 training and data | The audit of 15 TrafficMOT images found examples where motorcycle boxes include the rider without a separate person label. | Find or prepare labeled fixed-camera sequences with compatible rider geometry before the training gate. |
| CampusFlow transfer | The locked source-threshold run reached 84.84% micro F1 over 21,927 frames. Against shared confidence with the same NMS, the gain is +2.89 pp, paired 95% interval +1.33 to +4.25 pp. | Check the remaining external CLAHE, crop and precision pilots. |

[Dev detector results](NEXT_DEV_SCORES.csv) · [Recall ceilings](next_e1/candidate_recall_ceiling.csv) · [Locked run](campusflow_next/run/D1_PROGRESS.md) · [Gamma experiment](next_e6/PROGRESS.md)






Final same-class NMS reached **81.95%** on the locked prediction replay with exact integrated-function parity on all 11 clips. [Replay](campusflow_next/nms_055_replay.json) | [Direct rerun](campusflow_next/nms_direct/PROGRESS.md)

The [logistic camera holdouts](next_e1/source_logistic_holdout.json) improved over the fixed shared-confidence baseline in all three cameras. Relative to the [fixed full/crop thresholds with the same final NMS](next_e4/yolo26x_1536/source_with_nms_dev.json), logistic added 86 FP and lost 38 TP. The calibration branch does not advance to CampusFlow.

The [complete confidence-transfer comparison](campusflow_next/source_transfer/paired_summary.json) covers all 11 clips. Day F1 increased by 2.40 pp and dark F1 by 4.09 pp. The class and clip counts reconcile exactly with aggregate TP, FP and FN.

In the [100-frame precision pilot](next_e3/precision_pilot/PROGRESS.md), total command time was 93.1 seconds in FP32 and 66.1 in FP16. With the frozen source thresholds, micro F1 was 58.29% in FP32 and 58.04% in FP16. Three TP were lost and five FP added. Retain FP32 for the reference configuration. [Paired frozen-threshold scores](next_e3/precision_pilot/paired_frozen_source_scores.json)


Exploratory class-aware transfer replay on external cameras scored 60.76% with source thresholds for person and motorcycle, 63.53% after adding car, and 63.40% with source thresholds for all classes. Keeping the already-frozen all-class run as the primary comparison. [Class and camera results](next_e1/class_source_dev.json)
