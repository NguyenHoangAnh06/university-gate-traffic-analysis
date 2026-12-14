# Pilot annotation-workflow comparison

**Status: PENDING** — fill this report only after the five blind Gold segments pass `scripts/08_validate_gt.py --require-verified --check-images`.

The five pilot segments and every label/statistic derived from the 13 self-recorded videos remain external-test-only. This comparison measures annotation assistance and must not train or fine-tune the research model, choose a research checkpoint, or tune its thresholds.

## Frozen pilot conditions

| Segment | Site | Sampling FPS | Gold frames | Annotator minutes | Reviewer minutes |
|---|---|---:|---:|---:|---:|
| `hust_001_pilot` | HUST | 10 candidate | 250 | pending | pending |
| `neu_002_pilot` | NEU | 10 candidate | 250 | pending | pending |
| `huce_002_pilot` | HUCE | 10 candidate | 250 | pending | pending |
| `vutm_001_pilot` | VUTM | 10 candidate | 250 | pending | pending |
| `ptit_001_pilot` | PTIT | 10 candidate | 250 | pending | pending |

Update the final sampling rate from the audited `data/gold_segments.csv`; do not call the candidate rate final until `configs/evaluation.yaml` is frozen.

## Workflow results

| Workflow | Checkpoint SHA256 | Detector candidates | Missed Gold objects | False positives | Class errors | Track disagreements / ID issues | Human edit minutes | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| YOLO + BoT-SORT | pending | pending | pending | pending | pending | pending | pending | pending |
| YOLO + ByteTrack | pending | pending | pending | pending | pending | pending | pending | pending |
| YOLO + selected tracker + SAM2 (only if useful) | pending | pending | pending | pending | pending | pending | pending | pending |
| Final human-verified Gold | n/a | n/a | 0 unresolved | n/a | 0 unresolved | 0 unresolved or adjudicated | pending | pending |

Record the exact proposal run IDs, configuration hashes, how false negatives were reviewed, and whether any SAM2 mask drift or identity issue increased review effort. If SAM2 has no measured benefit, state that it was excluded.

## Decision and limitations

- Selected annotation workflow: pending.
- Frozen benchmark FPS and scope: pending.
- Known unresolved limitations: pending.
- Adjudicator and decision timestamp: pending.

Do not replace `PENDING` with `COMPLETE` until every row used in the decision is traceable to a completed run and the annotator/reviewer time and error measurements are recorded.
