# Annotation guideline — CampusFlow-MOT

**Version:** draft v0.1 for the pilot  
**Scope:** 13 self-recorded videos, reserved as an external test set  
**Status:** core label and integrity rules are fixed; edge-case examples must be reviewed and frozen before bulk annotation.

## 1. Data separation

- The 13 videos are test-only. Do not use their frames, annotations, tracks, class counts, or traffic counts to train or fine-tune a research model, choose a checkpoint, or tune its thresholds.
- YOLO, trackers, SAM2, and VLMs may propose annotations. Their output is never ground truth until a human has checked it.
- Keep source videos read-only. Any rotation or codec conversion creates a separate canonical copy with a recorded command and checksum.

## 2. Class taxonomy

| ID | Class | Include |
|---:|---|---|
| 0 | `pedestrian` | A person walking, standing, or otherwise moving on foot in the observed traffic area. |
| 1 | `motorcycle` | Motorcycles, scooters, and motorbikes, including electric motorcycles when the vehicle type is identifiable. |
| 2 | `car` | Passenger cars, taxis, SUVs, and passenger MPVs. |
| 3 | `bus` | City buses and identifiable large passenger coaches. |
| 4 | `truck` | Trucks and identifiable cargo vehicles. |

### Edge cases

- A person riding or sitting on a motorcycle is not a separate `pedestrian`. Annotate the motorcycle as an object. A person who has dismounted and is walking is a `pedestrian` while on foot.
- A person pushing a motorcycle is a `pedestrian`; annotate the motorcycle too if its body is identifiable.
- Bicycles and clearly pedal-powered electric bicycles are out of scope. Do not relabel them as `motorcycle`. Record them as `out_of_scope`; use an ignore region only when the evaluation protocol requires it to prevent an out-of-scope object from unfairly affecting a score.
- For a pickup, use `truck` when the cargo-bed form is clear; otherwise send it to `uncertain` for reviewer decision. Passenger vans/MPVs are `car`; cargo panel vans are `truck` when their cargo use/body is identifiable.
- Classify an emergency vehicle by its base vehicle body (for example, ambulance van as cargo/passenger van only when the body supports that class), not by its emergency markings alone. Escalate ambiguous cases.
- If a class cannot be distinguished reliably, mark `uncertain` / `needs_review`; do not force the nearest class.

## 3. Bounding boxes and visibility

- Coordinates use pixels in the canonical frame after applying the recorded rotation. Store top-left `(x1, y1)` and bottom-right `(x2, y2)` with `0 ≤ x1 < x2 ≤ width` and `0 ≤ y1 < y2 ≤ height`.
- Draw the box around the object itself. For a motorcycle, do not create a pedestrian box for the rider; keep the motorcycle extent separate where it can be identified. If rider and vehicle cannot be separated reliably, mark the case for review.
- For an object cut by the image boundary, clip the box to the image and set `truncated=true`. Omit it only when the visible evidence is insufficient to identify its class.
- For partial occlusion, annotate the estimated full object extent consistently and set `occluded=true` when the class and extent are still supportable. Do not shrink a box to the visible mask by default.
- For complete occlusion, do not draw a box in frames where the object is not visible. Reuse its track ID after reappearance only when identity is supported by evidence.
- Do not apply a fixed minimum pixel size before the pilot. Put unresolvable tiny objects in the review queue rather than inventing a class or box.
- SAM2 masks are evidence for review only; do not convert them directly into GT boxes.

## 4. Tracking IDs and labels

- Assign IDs starting at 1, unique within one video. IDs do not carry across videos.
- Keep the same ID for the same object throughout a sequence, including after a short supported occlusion. Never reuse an ID for another object.
- Keep the class consistent for one track. Review class flips, merges, splits, and suspected ID switches across the full affected segment; do not repair only one isolated frame when the identity change spans a track section.
- A stationary vehicle remains a detection/tracking object. Exclude it only from line-crossing counts when it has not crossed the counting line.

## 5. Annotation record

The canonical per-object/per-frame record should contain at least:

```json
{
  "video_id": "hust_001",
  "frame_idx": 125,
  "timestamp_ms": 12500,
  "track_id": 17,
  "class_id": 1,
  "bbox_xyxy": [120.5, 210.0, 174.2, 325.0],
  "occluded": false,
  "truncated": false,
  "ignore": false,
  "annotation_status": "needs_review",
  "source": ["yolo", "botsort"],
  "detector_confidence": 0.74
}
```

`detector_confidence` describes only the detector proposal. It is not confidence in the ground-truth label. After human verification, record reviewer, review time, and revision ID in the audit log.

## 6. Human verification and benchmark scope

- Review every frame in each published Gold segment, including frames with no model detections. Check both false positives and missed objects.
- The initial Gold pilot should use continuous 20–30 second clips across the five sites, with difficult and sparse traffic represented. Select and record the clips before evaluating research models.
- A benchmark FPS such as 10 FPS is a pilot option, not a source-video property. Freeze it only after inspecting frame mapping and annotation cost. Report tracking metrics at the actual benchmark FPS and scope.
- For full-video flow evaluation, verify line-crossing events independently by time, class, and direction. Do not derive reference counts from the same tracker being evaluated.
- If only short Gold segments receive box/ID labels, report detection and tracking metrics only on those segments. Full-video flow events can have a separate scope.

## 7. Required quality checks before release

- Every Gold frame was human-checked; all severe issues are closed.
- No invalid/out-of-frame box, invalid class ID, duplicated `(video_id, frame_idx, track_id)`, or unsupported ID reuse remains.
- Reviewers inspect sampled empty frames for missed objects and independently audit a stratified sample of labels and difficult cases.
- Canonical annotations, COCO, MOT, and flow events agree on video/frame/class/identity conventions.
- Freeze a versioned release with source hashes, frame mapping, guideline version, tools/checkpoints, QA report, and export checksums.
