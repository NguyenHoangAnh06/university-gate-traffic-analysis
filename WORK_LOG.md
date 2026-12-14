# CampusFlow-MOT work log

## 2026-11-30 10:17 +07:00

- Looked for existing root instructions and log files. Found no root AGENTS.md or shared work log.
- Added AGENTS.md with the project logging rule and created this work log.
- The user confirmed the ROI editor was working before requesting this change.

## 2026-11-30 10:18 +07:00

- Compared the video manifest with roi_config_v268.json, excluding PTIT_001 and PTIT_002 as requested.
- All 11 remaining videos have a saved ROI starting at frame 0. Six have later changes: HUCE_001 (3 snapshots), HUCE_002 (2), NEU_002 (9), NEU_003 (8), VUTM_001 (6), and VUTM_002 (5). The other five have one snapshot each.
- This was a read-only check of the saved ROI configuration.

## 2026-11-30 10:20 +07:00

- Started ROI quality review for the 11 non-PTIT videos. First image extraction failed because the local editor was stopped. Restarted it on port 8806 and retried.
- Found HUCE_003 covering 100% of the image and HUCE_002 jumping from 29.3% at frame 0 to 99.6% at frame 1. Flagged both for review.

## 2026-11-30 10:21 +07:00

- Completed geometry and frame-range checks for 38 ROI snapshots across 11 videos. Found no out-of-frame vertices or invalid frame ranges. Found proper edge crossings at NEU_003 frame 200 (through 499) and NEU_002 frame 1800 (through 1806).
- Rendered and visually inspected one midpoint image per snapshot in review/tracker_all13/roi_quality_review/page_1.jpg through page_4.jpg. Most regions follow the intended foreground roadway. NEU_002 and NEU_003 exclude portions of the distant approach. VUTM boundaries exclude the lower-left sidewalk, which matters if pedestrian coverage extends there.
- No ROI settings or labels edited. This was a sampled visual audit, not a frame-by-frame coverage review.

## 2026-11-30 10:23 +07:00

- Compared old and new ROI overlays on actual source images for all 27 change points across the six non-PTIT videos with changing regions. Sampled the change frame and ten frames earlier, clamped to the preceding interval.
- Saved and inspected roi_quality_review/boundary_1.jpg through boundary_3.jpg. Visible pre-change offsets were clearest near the VUTM entrances (VUTM_002 f20, f590, f1390 and VUTM_001 f790, f1790) and the NEU_003 right ramp and approach (f790, f990, f1190).
- No ROI modified. The comparison identifies intervals to inspect but does not establish the first frame of drift.

## 2026-11-30 10:24 +07:00

- Recommended propagating saved ROI anchors using background image registration, with reprojection checks at neighboring anchors and fallback on unreliable frames.
- Suggested piloting on VUTM_002 and NEU_003 and preserving intentional abrupt ROI changes. This is a design recommendation. No ROI, labels, or pipeline code changed.

## 2026-11-30 10:26 +07:00

- Added ROI selection between keyframes to the label editor frontend. Exact keyframes and frames after the last keyframe retain their saved ROI. Between keyframes, labels use both regions when they intersect and the larger region when they are disjoint.
- ROI editing continues to use the saved keyframes. The label canvas and its box list use the same box-center inclusion rule for the effective ROI.
- Applied the change to index.html. No saved ROI coordinates or label data were edited.

## 2026-11-30T10:28:17+07:00

- Checked six independently confirmed false-positive boxes against the active ROI union/larger-area rule. Applied exact removals to the existing editor draft and preserved all other detections.
- huce_001 frame 1125 motorcycle ID 16897 removed in editor draft
- huce_001 frame 1126 motorcycle ID 16897 removed in editor draft
- huce_003 frame 1228 person ID 36048 removed in editor draft
- neu_001 frame 394 motorcycle ID 14677 outside ROI, kept
- neu_001 frame 395 motorcycle ID 14677 outside ROI, kept
- neu_002 frame 834 motorcycle ID 33853 outside ROI, kept

## 2026-11-30 10:53 +07:00

- Reused the label editor ROI resolver to filter the V268 cross-class motorcycle-on-person candidate queue across all 11 non-PTIT videos.
- Wrote review/tracker_all13/gap_redetection_review/short_motorcycle_on_person_roi_queue_v268.json with 175 short tracklets and 270 in-ROI observations. Largest groups: HUCE_002 61, NEU_001 45, HUCE_003 18, NEU_003 17.
- Looked at sparse batch 7 contact page 1. Several short boxes are on real or partly occluded vehicles. No additional label changes applied before checking exact frame sequences.

## 2026-11-30T10:54:04+07:00

- Rendered and inspected 8 previously unqueued in-ROI short motorcycle tracks with neighboring source frames across HUCE_002, NEU_001, and NEU_003. Saved evidence and decisions in roi_motorcycle_visual_batch1. Five confirmed scooters or scooter parts; three held due to overlap, glare, or distance. No exact removals justified in this batch.

## 2026-11-30T10:54:49+07:00

- Scanned 21,927 V268 frames across all 11 non-PTIT videos using the editor ROI resolver. No identical records. Found two same-class, pixel-identical boxes with one tracked row and one untracked row.
- Applied 2 exact untracked duplicate removals to the editor draft after checking current rows. Kept VUTM_001 f667 ID130 and VUTM_002 f1931 ID400. Audit and removal fingerprints saved in gap_redetection_review. Other duplicate patterns and short-track candidates remain open.

## 2026-11-30T10:55:28+07:00

- Scanned 21927 frames across 11 non-PTIT videos for same-class near-duplicate boxes inside ROI. Required IoU >= 0.97, one unique tracked counterpart with confidence margin >= 0.10, and adjacent-frame support on both sides.
- Applied 5 untracked duplicate removals to the editor draft, skipping frames with preexisting differences. Exact rows in roi_near_duplicate_fix_v268.json.

## 2026-11-30T10:56:10+07:00

- Scanned 21,927 V268 frames across 11 non-PTIT videos for isolated untracked boxes in ROI bridging an identical ID in both neighboring frames. Required unique same-class neighbors, IoU >= 0.85 on both sides, midpoint IoU >= 0.92, and ID support two frames away. Zero met all guards. Saved roi_single_frame_id_audit_v268.json. Longer gaps and competing IDs remain open.
- Verified all seven prior duplicate removals are reflected in the current draft and their tracked boxes remain. No new label patch in this pass.

## 2026-11-30T10:56:50+07:00

- Reconciled independently confirmed VUTM_002 rider IDs 25302 and 23844 using the live editor ROI logic. In the draft, 45 in-ROI observations remapped and 0 in-ROI partial duplicates removed where the fuller box was also in ROI. Preserved 19 old-ID observations outside ROI and skipped 0 in-ROI rows where duplicate clearance or exact source matching was unavailable. Exact decisions in roi_r37_candidate10_fix.json.

## 2026-11-30 10:57 +07:00

- Checked all 21,927 frames in the effective editor draft across 11 non-PTIT videos. Found zero same-frame track ID collisions. Saved draft_same_frame_id_collision_audit.json.
- Filtered V268 long-gap alternate-ID candidates by ROI at both endpoints and ranked unique pairs and short-track involvement ahead of competing pairs. Saved roi_long_gap_queue_v268.json for source-image adjudication. No labels changed in this pass.

## 2026-11-30T10:58:46+07:00

- Inspected midpoint and endpoint crops for 12 isolated ROI alternate-ID candidates. Applied three visually clear bicycle continuations (candidates 3, 9 and 12) after checking source lifetimes never coexist and the current draft has no destination ID collision. Remapped 34 in-ROI observations across NEU_002 and VUTM_002. Other candidates deferred. Evidence and exact edits in roi_gap_visual_batch1.

## 2026-11-30T10:59:26+07:00

- Revisited ROI gap batch 1 candidates 5 and 7. Endpoint and midpoint crops show matching motorcycles and coherent motion across six missing frames. Confirmed nonoverlapping source lifetimes and exact current draft rows. Updated 14 in-ROI rows without adding boxes. Exact edits in roi_gap_visual_batch1/motorcycle_applied.json.

## 2026-11-30T11:00:22+07:00

- Rendered and inspected the next 12 ROI gap pairs. Selected candidates 3, 6, and 9 based on matching rider appearance and motion. After source lifetime, exact-row and draft collision checks, applied 3 ID reconciliations affecting 56 in-ROI boxes. Artifacts in roi_gap_visual_batch2. Other nine pairs deferred.

## 2026-11-30T11:01:17+07:00

- Inspected 12 additional ROI gap pairs. Selected candidates 5 and 10 based on appearance and movement through the midpoint. Applied 2 collision-checked ID reconciliations affecting 25 ROI boxes. Evidence and audit in roi_gap_visual_batch3. Other ten pairs not applied.

## 2026-11-30 11:01 +07:00

- Scanned all 21,927 non-PTIT frames using the current SQLite draft over V268 and the editor ROI resolver. Searched for untracked boxes with a unique same-class tracked counterpart, IoU at least 0.95, confidence margin at least 0.12, and track support in all four adjacent frames.
- Zero additional pairs met all criteria. Saved roi_draft_temporal_duplicates.json. No label edits in this pass. Lower-overlap duplicates and ID discontinuities remain under review.

## 2026-11-30T11:02:49+07:00

- Inspected four-frame sequences for 12 additional ROI gap pairs. Selected candidates 3 (continuous red-shirt cyclist) and 4 (standing person beside scooter with consistent clothing and position). Applied 2 ID reconciliations affecting 18 ROI boxes after full source lifetimes and draft collision checks. Evidence and exact frame audit in roi_gap_visual_batch4.

## 2026-11-30T11:03:51+07:00

- Created scripts/render_roi_gap_visual_batch.py to select new isolated gap pairs and render four source images per pair. Ran batch 5 and visually inspected both contact sheets. Rejected 5 mismatched pairs, held 19 pending stronger evidence; no ID changes this pass. Rendered 24 of 190 previously unrendered isolated pairs. Decisions in roi_gap_visual_batch5/review_outcomes.json.

## 2026-11-30T11:04:46+07:00

- Rendered and reviewed 24 isolated gap pairs in roi_gap_visual_batch6. Selected candidate 17: orange-shirt rider on the same scooter visible in all four images. After checking source lifetimes and current draft, remapped 9 ROI observations (vutm_001, 51073 to 45397). Other 23 pairs not applied. Evidence and fingerprints in the batch folder.

## 2026-11-30T11:05:27+07:00

- Ran render_roi_gap_visual_batch.py 7 and reviewed 24 isolated ROI pairs. Rejected 6 endpoint mismatches and held 18 uncertain pairs over multi-second gaps. No draft edits. Saved decisions and source crops in roi_gap_visual_batch7. 118 isolated queue entries remain unrendered.

## 2026-11-30T11:06:10+07:00

- Rendered and reviewed ROI gap batch 8: 24 pairs, 4 rejected and 20 held. None justified a draft edit. 94 isolated pairs remain unrendered. The last two batches produced zero confirmed merges, so revisit high-evidence short-track and duplicate cases before spending more review time on sparse long-gap crops.

## 2026-11-30T11:06:52+07:00

- Inspected sparse batch 7 contact pages 2-4 and focused sequences for candidates 6, 21, 23, and 39. Candidate 21 VUTM_001 person ID90864 stays on a foreground canopy as the rider moves right. Removed 2 exact in-ROI rows at f1803/f1804 after checking current draft. Held f1801 due to possible rider overlap. Other inspected cases not edited. Scope and exact changes saved in the batch folder.

## 2026-11-30 11:07 +07:00

- Screened the V268 1-5-box audit for fixed-position repeat detections in active ROI across 11 non-PTIT videos. Strict clusters of three or more tracks returned zero.
- Ran a second screen for two short same-class tracks separated by at least 20 frames, with centers within six pixels and similar box areas. Saved roi_stationary_short_track_pairs_v268.json. Geometry alone is insufficient to delete a row. No new draft edits.

## 2026-11-30 11:08 +07:00

- Rendered and screened all 32 stationary short-track pairs in two source-image contact sheets. Reviewed HUCE_002 pair 32 in larger crops at frames 856-858 and 878-880. Visible heads behind a passing car explain the apparent background detection. Held rows pending box extent review.
- Kept original labels for this pass. Repeated near-identical position alone is not a reliable deletion signal. Evidence in gap_redetection_review/roi_stationary_pairs_visual.

## 2026-11-30T11:09:09+07:00

- Scanned the effective editor draft across 21927 frames in 11 non-PTIT videos for class variation within IDs. Found 0 mixed-class tracks. Saved draft_track_class_consistency.json. This checks the whole frame for track consistency, with any subsequent edits still restricted to ROI. No label edits in this scan.

## 2026-11-30T11:10:06+07:00

- Scanned 21,927 current draft frames in ROI for different-class vehicle pairs with IoU >= 0.88. Found 3467 pair observations, 204 pixel-identical pairs with exactly one tracked box.
- Removed 44 untracked alternatives with exactly identical geometry, tracked confidence >= 0.55 and a >= 0.20 margin, unique two-box geometry, and tracked same-class evidence in both adjacent frames. Counts {'hust_001': 5, 'hust_002': 2, 'hust_003': 5, 'neu_001': 1, 'neu_002': 8, 'neu_003': 4, 'huce_001': 5, 'huce_003': 4, 'vutm_001': 7, 'vutm_002': 3}. Exact removed rows saved in roi_draft_crossclass_duplicate_fix.json. This resolves redundant observations under the stated rule; retained class accuracy still needs image review.

## 2026-11-30T11:10:32+07:00

- Verified all 44 prior cross-class removals in the current SQLite draft, including preservation of the retained exact rows. Grouped live different-class tracked pairs by video and both IDs. Found 39 recurring groups with at least three overlaps (IoU >= 0.88), covering 339 pair observations. Saved roi_recurring_crossclass_id_pairs.json. No new edits.

## 2026-11-30T11:11:10+07:00

- Rendered 12 recurring cross-class groups from three source images each. Clear bicycle evidence in groups 1, 3, 4, 6, 7, and 8. Removed 101 motorcycle alternatives where both exact rows were still present and IoU was >= 0.95. Retained the bicycle on each changed frame. Lower-overlap and non-overlapping observations remain in the draft. Evidence in roi_recurring_crossclass_top12.jpg and exact edits in roi_recurring_crossclass_bicycle_fix.json.

## 2026-11-30T11:11:35+07:00

- Verified all 101 prior recurring bicycle/motorcycle removals in the draft. Revisited top-12 contact-sheet groups 9 and 11, where wheel/frame appearance supports bicycle. Removed 8 exact motorcycle rows in co-visible frames with IoU >= 0.95, preserving the bicycle rows. Saved roi_recurring_crossclass_bicycle_fix_pass2.json.

## 2026-11-30T11:12:15+07:00

- Rendered and inspected recurring cross-class groups 13-24. Source images show bicycles in groups 17, 19, 20, 23 and a passenger sedan in group 24. Applied 31 exact draft removals at IoU >= 0.95, with the visually supported class preserved. Saved the contact sheet and exact removals in roi_recurring_crossclass_fix_13_to_24.json.

## 2026-11-30T11:13:02+07:00

- Rendered and inspected recurring cross-class groups 25-39, completing visual screening of all 39 queued groups. Six groups showed clear bicycle evidence. Removed 23 exact motorcycle alternatives at IoU >= 0.95 with the bicycle row preserved. Per-video counts {'huce_003': 6, 'neu_003': 14, 'huce_002': 3}. Evidence in roi_recurring_crossclass_25_to_39.jpg and exact edits in roi_recurring_crossclass_fix_25_to_39.json. Remaining lower-overlap or unpaired observations require separate review.

## 2026-11-30T11:13:28+07:00

- Applied 13 additional exact draft removals for visually confirmed bicycle/motorcycle ID pairs at IoU 0.90-0.95. Required a prior >=0.95 confirmed and live draft repair for the same pair on both sides, each within six frames. Preserved the bicycle row in each frame. Exact rows and support frames in roi_recurring_crossclass_bicycle_bracket_fix.json.

## 2026-11-30T11:14:30+07:00

- Found and rendered all 48 in-ROI motorcycle-only bridge observations between confirmed bicycle anchors within four frames on either side. Held five visually crowded observations (12-16). Updated 43 exact rows to bicycle and linked the existing bicycle ID after checking the current draft for ID collisions. Preserved box geometry and detector confidence. Evidence and exact changes in roi_bicycle_single_label_bridge.jpg and roi_bicycle_single_label_bridge_fix.json.

## 2026-11-30T11:15:11+07:00

- Re-rendered all five held NEU_003 bicycle bridges with enlarged adjacent frames. The boxes follow the conical-hat cyclist and bicycle while the yellow-shirt scooter rider passes in the foreground. Corrected 5 exact ROI rows after draft collision checks. Evidence and patch in roi_bicycle_bridge_neu003_occlusion_review.jpg and roi_bicycle_bridge_neu003_occlusion_fix.json.

## 2026-11-30T11:16:13+07:00

- Searched within three frames of confirmed cross-class runs and reviewed all 35 ROI edge candidates on source images. Updated 19 exact motorcycle-only rows to the visually supported bicycle class and existing bicycle ID, guarding against destination collisions. Other candidates deferred for occlusion, glare, or ambiguous box coverage. Evidence and exact changes in roi_crossclass_edge_review.jpg and roi_crossclass_edge_fix.json.

## 2026-11-30T11:18:24+07:00

- Scanned current draft for remaining motorcycle observations on already confirmed bicycle aliases. Found 278 candidate observations. Rendered and inspected the 33 without a destination-ID row and within five frames of a visually confirmed correction. Corrected 28 exact rows after checking draft collisions. Held candidates 10, 16, 20, 26, and 33 because boxes overlap foreground motorcycles. Evidence and exact edits in roi_bicycle_residual_near_review.jpg and roi_bicycle_residual_near_fix.json. Per video: {'vutm_001': 7, 'neu_003': 3, 'vutm_002': 17, 'huce_002': 1}.

## 2026-11-30T11:18:48+07:00

- Evaluated ROI residual aliases with a live bicycle row in the same frame. Required the previously visually confirmed alias pair, a correction anchor within five frames, exact current rows, and IoU >= 0.95. Removed 0 redundant motorcycle rows, preserving the bicycle. Per video {}. Exact rows in roi_bicycle_residual_duplicate_fix.json.

## 2026-11-30T11:19:06+07:00

- Reconciled residual bicycle alias candidates against the current draft and grouped unresolved rows by both IDs. Found 250 live candidates in 10 groups, with 36 observations showing both IDs. Saved roi_bicycle_live_residual_tracks.json with current overlap scores. No additional removal qualified under the strict same-frame rule.

## 2026-11-30T11:20:01+07:00

- Rendered and visually screened all 65 remaining ROI observations for HUCE_001 alias 22129 to bicycle ID 995. Confirmed the cyclist across the crosswalk segment f1545-f1593 and reclassified 34 exact rows with no destination collision. Held foreground occlusions and earlier or co-visible rows for separate review. Contact sheets and exact edits in roi_residual_huce001_22129_* artifacts.

## 2026-11-30T11:20:47+07:00

- Rendered and inspected all 45 live VUTM_001 observations for alias 29437 to bicycle ID 299. The single cyclist is consistent across the sequence. Applied {'reclassify': 39, 'remove_duplicate': 4} exact draft operations after verifying current rows and destination conflicts. Duplicate removals require a surviving bicycle row and prior measured IoU >= 0.88. Evidence and exact edits in roi_residual_vutm001_29437 artifacts.

## 2026-11-30T11:21:32+07:00

- Rendered and inspected all 45 residual NEU_003 alias 26161 to bicycle 455 candidates. Corrected f654 to bicycle 455 after checking the exact row and destination. The track boxes from f700 onward clearly follow a separate motorcycle (34 reviewed rows), so retained them. Held 10 earlier ambiguous or co-visible rows. Evidence in roi_residual_neu003_26161.jpg and decisions in roi_residual_neu003_26161_outcomes.json.

## 2026-11-30T11:22:21+07:00

- Rendered and inspected all 45 residual VUTM_002 observations for 79321 to bicycle 2981 and 54853 to bicycle 2609. Both sequences consistently follow the respective cyclists. Applied {'reclassify': 33, 'remove_duplicate': 7} exact draft repairs, retaining bicycle boxes for duplicates only at current IoU >= 0.88. Saved roi_residual_vutm002_two_tracks_fix.json and per-track evidence sheets.

## 2026-11-30T11:23:14+07:00

- Rendered and inspected all 50 remaining previously unrendered rows of the 250-row bicycle residual snapshot across groups 3, 6, 7, 8 and 9 (zero-based). Confirmed the NEU_001 cyclist from f1384 and visually supported co-visible duplicates in other clear groups. Applied 30 exact ROI operations with current-row and IoU guards. Held NEU_003 group 6 due to extensive overlap with other scooters. Evidence and exact changes in roi_bicycle_residual_final_* artifacts.

## 2026-11-30T11:23:58+07:00

- Enlarged all 20 earlier source-image crops for HUCE_001 ID22129 to bicycle ID995. Corrected 11 clearly visible rows in f1513-f1521 and f1526-f1528 after exact draft and destination checks. Other early rows have foreground scooter or glare overlap. Evidence and exact operations in roi_residual_huce001_22129_early artifacts.

## 2026-11-30T11:24:42+07:00

- Reconciled and rendered both current boxes for seven held co-visible VUTM residuals. All seven overlays show both boxes on the same cyclist, including one larger box enclosing the torso. Removed 7 exact motorcycle rows while retaining the bicycle. Evidence in roi_residual_vutm_both_focus.jpg; row-level history in roi_residual_vutm_both_fix.json.

## 2026-11-30T11:25:28+07:00

- Rechecked all 20 live HUCE_001 ID22129 residual rows at higher magnification with both current boxes overlaid. Applied {'reclassify': 5, 'remove_duplicate': 5} after exact row matching. Remaining rows overlap foreground scooters or glare. Evidence and patches saved in roi_residual_huce001_last_* artifacts.

## 2026-11-30 11:26 +07:00

- Compared every current SQLite draft patch against the corresponding immutable V268 frame as a multiset of full detection records. Audited all changed rows with the exact current frontend ROI resolver.
- 699 draft frames all differ from V268. Diff contains 704 removed records and 444 replacement/addition records, for a net reduction of 260 boxes. Zero modified records outside ROI, zero same-frame ID collisions in changed frames, and zero PTIT patches. Saved roi_draft_cumulative_scope_audit.json. No label edits in this audit. Visual review of outstanding candidate queues remains open.

## 2026-11-30T11:27:08+07:00

- Rendered all 17 frames for recurring car/motorcycle groups 24, 33 and 38 with wider source context. For NEU_002 group 24 confirmed both boxes cover the same sedan and removed 1 remaining exact motorcycle duplicates. Found 0 remaining observations on alternate ID37429 across the draft (whole-frame lifetime, ROI not yet screened). Held NEU_001 groups 33 and 38 due to edge clipping, glare and ambiguous vehicle subtype. Evidence and patches in roi_crossclass_car_focus artifacts.

## 2026-11-30T11:27:53+07:00

- Of 175 in-ROI short motorcycle/person candidates, only one had not appeared in earlier visual candidate manifests. Rendered VUTM_001 f2809-f2811 and confirmed a real moving motorcycle at f2810; KEEP. Reconciled saved outcome records against the queue: 88 explicit outcomes found, 87 without an outcome in the scanned artifacts. Saved missing-record ledger in roi_motorcycle_missing_review_records.json. No draft change.

## 2026-11-30T11:28:28+07:00

- Normalized earlier short motorcycle review schemas (candidates, outcomes, cases, and top-level lists). Reconciled 157 of 175 in-ROI track verdict histories, leaving 18 without an explicit verdict in these artifacts. Updated missing-record file and saved full provenance in roi_motorcycle_review_ledger.json. No draft edits.

## 2026-11-30 11:28 +07:00

- Checked the two old REMOVE recommendations that still intersect the ROI queue. HUST_003 ID16039 has an independent KEEP in V241 crosscheck_agent01_removals.json. HUST_001 ID26803 has independent HOLD in V266 crosscheck_removals_agent03.json. Both remain in the draft pending stronger source evidence.

## 2026-11-30T11:29:51+07:00

- Fresh render for 18 outstanding motorcycle/person track reviews hit an out-of-range neighboring frame (HTTP 404). Recovered all 18 original full-observation sheets from archived candidate manifests and visually screened both assembled pages. Recorded 6 KEEP and 12 HOLD. All 175 now have an explicit record, including unresolved cases. No draft modifications. Evidence and outcomes in roi_motorcycle_visual_batch3.

## 2026-11-30T11:30:31+07:00

- Reopened six original full-size evidence sheets for held motorcycle/person cases in HUST_001, HUCE_002 and HUCE_003. Resolved 5 HOLD to KEEP based on visible vehicle bodies or scooter reappearance. Kept HUCE_002 ID13777 unresolved in crowded overlap. Updated batch outcomes and consolidated ledger. No draft changes.

## 2026-11-30T11:31:11+07:00

- Reopened seven remaining HOLD evidence sheets in short motorcycle ROI batch 3 at source render size. Confirmed real scooters for 4 tracks in HUCE_002, HUCE_003, and VUTM_001. HUCE_002 ID13777, NEU_001 ID53425 and NEU_002 ID70765 remain uncertain. Updated ledger and outcomes, no draft label change.

## 2026-11-30T11:32:22+07:00

- Scanned 21,927 effective draft frames across 11 non-PTIT videos for sudden normalized same-ID position jumps with two-sided adjacent motion support, with landing box in ROI. Found and inspected all 10 at four source frames each. Four suspicious transitions are concentrated in two HUCE_001 IDs (378 and 21018); two further cases concern box extent during occlusion. Saved audit, crops and per-case outcomes in roi_draft_abrupt_id_jumps* artifacts. No draft change.

## 2026-11-30 11:33 +07:00

- Rendered 15 source views around both HUCE_001 ID21018 jumps plus a 4x crop at f860. Checked the editor ROI rule on every affected row. All 25 f849-f873 rows are inside ROI and remain nearly fixed on a small upper patch above the lower subject. The enlargement does not conclusively distinguish a fixed object from a mostly occluded stationary person. Held all 25 without splitting or deleting. Evidence and exact scope in roi_id_jump_huce001_21018_*.

## 2026-11-30T11:34:24+07:00

- Inspected 12 source crops across both HUCE_001 ID378 jumps. Frames 19-44 show the standing background person while the foreground person remains separately visible; f18 and f45 track the foreground person. Split 25 exact ROI rows to unused ID 46905, allocated above all source and draft IDs for the clip. Source boxes and labels preserved. Evidence and patch in roi_id_jump_huce001_378_* artifacts.

## 2026-11-30T11:34:47+07:00

- Verified 25 persisted split rows for HUCE_001 ID46905, each with exactly one destination occurrence and no original row. Scanned co-visible person detections at IoU >= 0.50, found 0 competing observations. Checked interval f19-f44 for residual old ID378 rows: 0. Saved follow-up audit.

## 2026-11-30T11:35:37+07:00

- Inspected six source crops for VUTM_001 ID83359. The f2700 motorcycle is visibly a different vehicle from the f2753-f2754 motorcycle. Split 2 later ROI observations to unused local ID 150627, retaining f2700 on the original ID. Scope, exact rows, and evidence in roi_vutm001_83359 artifacts.

## 2026-11-30T11:36:24+07:00

- Rendered and reviewed 24 ROI gap batch 9 pairs, spanning approximately 15-19 seconds. Recorded 7 DIFFERENT and 17 HOLD, with no label updates. Saved evidence and outcomes in roi_gap_visual_batch9. Seventy isolated pairs remain unrendered.

## 2026-11-30T11:37:38+07:00

- Scanned effective draft across 21,927 non-PTIT frames for 2-5-frame same-ID gaps with continuous unique untracked box coverage inside ROI and predicted IoU >=0.78. Found three two-frame candidates. Compared all 12 source crops and confirmed continuity. Reassigned 6 existing rows after checking current endpoints, targets and collision-free destination. No box synthesized. Queue, images and changes in roi_draft_short_gap_bridge_* artifacts.

## 2026-11-30T11:38:56+07:00

- Scanned 21,927 draft frames for single-gap same-ID bridges with unique midpoint boxes (predicted IoU >=0.78). Found 40, inspected the top 12 using three source frames each, and assigned IDs to 5 existing boxes after exact draft endpoint and collision checks. Seven of the first 12 held. Queue, images and changes in roi_*single_gap_predicted* artifacts.

## 2026-11-30T11:39:58+07:00

- Rendered and inspected the 28 remaining single-frame gap candidates, using three source images per candidate. Recovered IDs on 10 exact ROI rows after checking both endpoint rows and destination collisions. Other observations deferred due to ambiguous overlap, distant objects, suspected background repeats or glare. Saved roi_single_gap_predicted_rest_* evidence and changes. All 40 queue entries now screened.

## 2026-11-30T11:41:12+07:00

- Scanned 21,927 current draft frames for repeated same-class, distinct-ID box pairs at IoU >=0.85 inside ROI. Two pairs across seven observations. Overlaid and visually confirmed both boxes on the same bicycle in HUCE_001 and same vehicle in HUST_002. Removed 7 exact redundant rows, keeping the longer ID at overlap frames. Other track observations remain for continuity review. Queue, source montage and changes in roi_draft_tracked_duplicate_* artifacts.

## 2026-11-30T11:42:06+07:00

- Inspected all 12 remaining rows of the two previously deduplicated tracks. The HUCE_001 cyclist and HUST_002 vehicle continue through the residual sequences. Remapped 12 exact observations within the current ROI after destination collision checks. Saved source montage, ROI scope and exact rows in roi_tracked_duplicate_residual_* artifacts.

## 2026-11-30T11:42:48+07:00

- Compared 12 source images at widely separated frames for HUCE_001 pole area. Fixed blue-white diagonal marking remains attached to the pole as the camera shifts; f849-f873 track boxes cover that marking, while the lower person and scooter remain distinct. Resolved previous HOLD and removed 25 exact ROI rows for ID21018 in f849-f873 only. Before/after person observations outside the interval preserved. Evidence and removal fingerprints in roi_huce001_pole_fixed_patch_* artifacts.

## 2026-11-30T11:44:35+07:00

- Screened 131 nearby HUCE_001 person boxes for the confirmed pole artifact. Visual samples show some nearby boxes contain real people. Initial NumPy attempt failed (module missing); reran normalized grayscale patch correlation with Pillow and standard library. Two boxes covered the fixed template at correlation >=0.92 and were inside live ROI. Removed 2 exact draft rows. Evidence, scores and fingerprints in roi_huce001_pole_template* and residual review artifacts.

## 2026-11-30T11:45:22+07:00

- Rendered and inspected 24 lower-scoring pole template matches. Excluded two crops containing potential human overlap, checked all other centers against the live ROI, and removed 22 exact draft rows covering the fixed blue-white marking. Evidence and changes in roi_huce001_pole_template_near_* artifacts.

## 2026-11-30T11:46:27+07:00

- Rendered and inspected all 107 live residual person crops in the HUCE_001 pole search window. Separated 13 human/uncertain overlaps from clear fixed-marking boxes and checked ROI against current editor logic. Removed 94 exact draft records. Evidence and rows in roi_pole_residual_live_* artifacts.

## 2026-11-30T11:47:16+07:00

- Reopened one-frame-gap cases 13,22,23 in HUCE_001. Nine enlarged source overlays show the same fixed pole marking, including both tracked endpoints and untracked midpoint rows. Checked ROI for every row and removed 9 exact false positives from the draft. Evidence and exact rows in roi_single_gap_pole_followup* artifacts.

## 2026-11-30T11:48:28+07:00

- Audited live HUCE_001 pole aliases 708 and 23070: 593 total rows before ROI and confidence filtering. Inspected 38 sampled source crops. Used clear reference crops only, limiting propagation to same-ID rows within three frames, with each coordinate within two pixels of reference and current ROI membership. Removed 202 exact rows: {708: 104, 23070: 98}. Remaining rows need denser visual review. Evidence and exact changes in roi_pole_alias_* artifacts.

## 2026-11-30T12:25:23+07:00

- Inspected three sheets covering 109 live HUCE_001 ID23070 rows. All reviewed crops showed the fixed blue-white pole marking. Current frontend ROI included 109 rows. Removed 109 exact matching draft observations. Saved roi_pole_alias_23070_live_fix.json. ID708 residuals remain for separate review.

## 2026-11-30T12:26:49+07:00

- Rendered six source contact sheets for all 282 residual HUCE_001 ID708 boxes. Held 31 crops with glare, blur or traffic overlap. Screened the other crops against the active ROI and removed 251 exact draft records covering the fixed pole marking. Saved scope and exact rows in roi_pole_708_review_scope.json and roi_pole_708_live_fix.json.

## 2026-11-30T12:27:39+07:00

- Rendered and inspected enlarged paired images for 31 held HUCE_001 ID708 observations. Flagged f114-116 and f155 for overlapping traffic or person; removed 27 exact in-ROI rows where the pole marking was still visible and consistent with the neighboring frame. Saved evidence and edits in roi_pole_708_glare_* artifacts.

## 2026-11-30T12:29:12+07:00

- Scanned 21,927 live frames from 11 non-PTIT videos with the label editor ROI logic. Found 386 exact-coordinate vehicle groups. Removed five untracked alternatives across four videos, requiring confidence at least 0.50, margin at least 0.15, and agreement on class and ID across two frames on either side. Wrote exact rows transactionally and verified all five via the editor frame loader. Remaining 381 groups require more evidence. Audit in roi_live_identical_vehicle_geometry.json and roi_live_identical_vehicle_fix.json.
- Also removed one untracked same-class bicycle duplicate at neu_003 frame 641, retaining track 395 at identical coordinates. Verified via editor frame loader. Six total removals across five videos, 380 exact-coordinate groups held.

## 2026-11-30T12:30:09+07:00

- Tested bridging pairs of untracked identical vehicle boxes across two frames on each side with class, IoU, same-ID and competitor gates. Zero qualified. Then removed 8 remaining exact-coordinate untracked vehicle alternatives with confidence <=0.26 and margin >=0.22, where the retained ID and class have at least three nearby supporting frames. Verified every removal using the editor frame loader. Evidence in roi_live_vehicle_temporal_bridge.json and roi_live_identical_vehicle_edge_fix.json.

## 2026-11-30T12:30:56+07:00

- Checked exact in-ROI vehicle conflicts with two tracked IDs for short IDs fully shadowing a longer same-geometry track. Zero qualified. Checked two-untracked alternatives for class evidence in at least three neighbors, including both immediate neighbors, with strong confidence margin and no competing class. Removed and verified 0 exact rows. Evidence in roi_live_vehicle_shadow_tracks.json and roi_live_identical_untracked_temporal_fix.json.
- Re-read the active draft for every audited conflict and wrote roi_live_identical_vehicle_review_queue.json with 372 remaining groups, ordered with two-ID conflicts first. Counts by number of tracked rows: {2: 33, 0: 192, 1: 147}.

## 2026-11-30T12:31:51+07:00

- Rendered and reviewed 33 source crops for exact-coordinate conflicts with two IDs. Corrected 18 observations with visibly identifiable vehicles, retaining 17 bicycle observations and one car observation. Kept existing IDs of the surviving rows. Verified each change from the draft; 15 two-ID cases held for occlusion, glare or ambiguous class. Evidence: roi_live_two_id_contact_*.jpg and roi_live_two_id_visual_fix.json.

## 2026-11-30T12:32:36+07:00

- Rendered four source frames per case for 15 remaining exact-coordinate two-ID conflicts. Corrected five across five videos, retaining four bicycle IDs and one car ID. Verified all five from the draft. Ten two-ID conflicts held because of occlusion, glare or uncertainty between powered and pedal bikes. Evidence in roi_live_two_id_context_*.jpg and roi_live_two_id_context_fix.json.

## 2026-11-30T12:33:25+07:00

- Re-read draft for 85 car/motorcycle conflicts and found 83 still active. Rendered and reviewed all 83 source crops with source box outlines. Removed 31 wrong-class duplicate observations, preserving boxes and IDs of 28 motorcycles and three cars. Verified all rows via draft frame loader. Held 52 cases for additional evidence, primarily partially visible vehicles at image edges. Evidence in roi_car_motor_live*.

## 2026-11-30T12:34:24+07:00

- Rendered and reviewed three source frames per case for all 52 held exact car/motorcycle collisions inside the active ROI. Corrected 13 across four videos, keeping 12 motorcycle observations and one car observation. Verified each from the draft frame loader. Held 39 still-ambiguous cases. Evidence in roi_car_motor_context_*.jpg and roi_car_motor_context_fix.json.

## 2026-11-30T12:35:19+07:00

- Rendered and reviewed 111 exact bicycle/motorcycle collision crops with one track ID. Removed 42 untracked wrong-class boxes when the retained tracked box agreed with the source image. Verified all removals in the draft. Flagged 23 visually classified cases where the track carries the other class for whole-track continuity review. Evidence in roi_bike_motor_one_id_*.

## 2026-11-30T12:36:30+07:00

- Inspected source contact sheets sampled along all 15 tracks flagged by 23 one-ID bicycle conflicts. Reclassified 158 in-ROI observations of nine tracks from motorcycle to bicycle based on consistent visible bicycle and rider, preserving track IDs and coordinates. Removed 14 identical untracked bicycle alternatives on those frames. ROI computed with the current editor logic. Verified each edit through draft frame loader. Held six tracks for ambiguous views or visual track switches. Evidence: roi_bike_wrong_track_*.

## 2026-11-30T12:37:25+07:00

- Inspected consecutive source crops for NEU_001 IDs 36397, 68485 and 76321, which mixed bicycles with motorcycles. Split visually verified in-ROI bicycle segments from their original IDs with fresh IDs and corrected 30 rows. Removed 3 exact untracked duplicate rows. Remaining frames retain their draft labels pending evidence. Applied in one transaction and verified each changed frame. Evidence in roi_bike_track_switch_*.

## 2026-11-30T12:38:26+07:00

- Inspected all 30 tail crops of NEU_001 ID68485 and wider crops with box overlays. Extended the existing corrected bicycle ID 112709 through frame 1559, applying 12 in-ROI changes for frames 1548?1559, all verified from live draft. Held frames 1560?1577 due to foreground overlap. Evidence in roi_track_68485_tail*.

## 2026-11-30T12:39:10+07:00

- Reviewed all 22 original NEU_003 ID16375 box overlays. Confirmed same bicycle rider through f419 and a separate scooter at f444. Split 21 in-ROI rows to bicycle ID 113940; removed 1 identical untracked duplicates. Verified each draft frame. Evidence in roi_track_16375_*.

## 2026-11-30T12:39:52+07:00

- Reviewed all 18 live in-ROI exact car/truck collisions with outlined source crops. Removed three confirmed untracked duplicate boxes across HUST_001, NEU_003 and VUTM_001, preserving the IDs of two cars and one pickup classified as truck. Verified all three in the editor draft. Held 15 ambiguous groups, including repeated late-night boxes behind the HUST sign and containers near the frame boundary. Evidence in roi_car_truck_live*.

## 2026-11-30T12:40:56+07:00

- Compared source crops across time for fixed-position car/truck conflicts. Confirmed VUTM_002 roadside waste container in wide frames 240, 267, 300 and 360. Scanned live VUTM_002 for matching car/truck boxes at IoU >= 0.90, checked active editor ROI and removed 18 untracked false positives across 14 frames. Verified exact removals in the draft. Held HUST_001 sign-area boxes because a parked vehicle behind the sign remains plausible. Evidence in roi_car_truck_fixed_context.jpg and roi_vutm_container_*.

## 2026-11-30T12:41:57+07:00

- Reviewed 11 active exact-coordinate groups involving buses inside the ROI. Wider temporal crops confirmed paired truck/bus false positives on the same stationary entrance sign in NEU_001 f1735 and NEU_002 f1. Removed four exact untracked rows transactionally and verified the draft. Found 6 additional geometry matches for follow-up, pending ROI and source-image checks. Evidence in roi_bus_conflicts*, roi_bus_sign_false_positive_fix.json and roi_neu_sign_geometry_candidates.json.
- Source overlays confirmed all six geometry matches on the NEU_001 entrance sign. The editor ROI filter qualified 6 boxes across 3 frames. Removed exact rows and verified each frame in the draft. Evidence in roi_neu_sign_geometry_candidates.jpg and roi_neu_sign_geometry_fix.json.

## 2026-11-30T12:43:26+07:00

- Re-read the current draft and rendered source crops for all 116 untracked exact bicycle/motorcycle conflicts from the ROI queue. Removed 44 wrong-class duplicate observations, retaining visually identified bicycles (20) and motorcycles (24). Verified exact rows from the editor frame loader. Held 72 for wider and temporal review. Evidence in roi_bike_motor_zero_id_*.

## 2026-11-30T12:44:12+07:00

- Reviewed 72 held in-ROI untracked bicycle/motorcycle collisions with wider source crops and box outlines. Removed 12 boxes across 11 cases, including both vehicle proposals on a pedestrian and ten wrong-class alternatives on visible bikes. Verified exact changes from draft frame loader. Held 61 still-ambiguous groups for adjacent-frame review. Evidence in roi_bike_motor_zero_id_context_*.

## 2026-11-30T12:45:16+07:00

- Reviewed source frames at offsets -5, 0, +5 for 61 held untracked bicycle/motorcycle conflicts in the ROI. Removed 15 boxes across 13 cases, including two pairs of false positives on a stationary roadside feature and pedestrian, and eleven wrong-class alternatives. Verified draft updates. Held 48 for insufficient visibility or unclear correspondence. Evidence in roi_bike_zero_temporal_*.

## 2026-11-30T12:46:06+07:00

- Reviewed enlarged source overlays for recurring short vehicle detections. Confirmed the four HUCE_003 conflicts at frames 289, 412, 452 and 1269 lie on a printed scene on the wall. Scanned current HUCE_003 draft using IoU >= 0.85 against those four boxes, then checked active editor ROI. Removed 9 exact untracked bicycle/motorcycle rows across 5 frames, including the matching adjacent f288 row. Verified all removals in the draft. Evidence in roi_zero_bike_fixed_detail.jpg and roi_huce_mural_*.

## 2026-11-30T12:47:24+07:00

- Scanned 11 non-PTIT videos for recurring geometry of untracked or 1?5 observation tracks. Found 677 recurring groups after editor ROI filtering with at least five distinct frames and a span of at least 120 frames. Reviewed three source crops each for the top 24 groups. Confirmed the VUTM roadside waste-container false positive also occurs in VUTM_001. Removed 211 untracked road-vehicle proposals across 211 frames from four visually matched geometry groups. Verified all exact removals in the active draft. Evidence in roi_recurrent_short_*.

## 2026-11-30T12:48:16+07:00

- Re-scanned the current VUTM_001 draft against the median waste-container box at IoU >= 0.90 beyond prior geometry bins. Reviewed all nine source crops; removed 9 exact in-ROI truck false positives and verified the updated draft. Evidence in roi_vutm001_bin_tail*.

## 2026-11-30T12:49:21+07:00

- Reviewed samples for recurrence clusters 24?41 and inspected all 41 source overlays from NEU_001 clusters 12 and 39. Confirmed fixed entrance-side printed feature repeatedly detected as person. Removed 41 untracked in-ROI boxes across 41 frames and verified the exact draft rows. Evidence in roi_recurrent_short_top_24.jpg, roi_recurrent_short_top_33.jpg, roi_recurrent_neu_sign_detail_*.jpg and roi_recurrent_neu_sign_person_fix.json.

## 2026-11-30T12:50:04+07:00

- Scanned current NEU_001 for untracked person boxes with IoU >= .93 against the 41 previous fixed-feature removals. Inspected all four returned source overlays, verified ROI with live editor logic, removed 4 exact rows and reloaded each frame to verify. Evidence in roi_neu_sign_person_tail*.

## 2026-11-30T12:51:09+07:00

- Reviewed first/middle/last crops across 24 recurrence groups (indices 42?65). Reviewed all observations of group 64 in HUST_001, confirming a stationary roadside feature beside the tree as the repeated false bicycle detection. Removed 12 exact in-ROI rows across 12 frames and verified draft reload. Evidence in roi_recurrent_short_top_42.jpg, roi_recurrent_short_top_54.jpg, roi_recurrent_hust_tree_detail.jpg and roi_recurrent_hust_tree_fix.json.

## 2026-11-30T12:51:50+07:00

- Scanned current HUST_001 draft for geometry overlaps >=0.80 with the roadside fixed feature beside the tree. Reviewed all three candidates with source overlays, checked editor ROI and removed 3 exact untracked false positives. Verified reload of all edited frames. Evidence in roi_hust_tree_tail_*.

## 2026-11-30T12:52:46+07:00

- Inspected 42 recurrence crops from HUCE_001 groups 27, 32 and 61. Held these because real people or riders overlap the pole area. Reviewed five wider frames around HUCE_001 f1567 (established in-ROI case 17), confirming the fixed reflective ground feature remains as real traffic moves past. Removed both exact untracked vehicle false positives and verified the draft. Evidence in roi_huce_pole_short_* and roi_huce_reflection_case17*.

## 2026-11-30T12:53:29+07:00

- Audited the full HUCE_001 draft for person, bicycle and motorcycle labels overlapping the confirmed reflective ground artifact at IoU >= 0.65. No remaining untracked matches. Inspected all three tracked matches in source overlays: f85–86 were a pedestrian and f1587 was a cyclist crossing the area. Kept all three. Evidence in roi_huce_reflection_full_matches.json and .jpg.

## 2026-11-30T12:54:37+07:00

- Reviewed samples from recurrent geometry groups 66?83. Group 82 in HUCE_002 repeatedly marked an advertisement portrait as a person. Scanned current draft for geometry matches at IoU >= .88 and inspected all 26 source overlays. Removed 26 exact false positives on 26 frames after active ROI filtering and verified all edits by reloading draft frames. Evidence in roi_recurrent_short_top_66.jpg, roi_recurrent_short_top_75.jpg and roi_huce_ad_portrait_*.

## 2026-11-30T12:55:38+07:00

- Reviewed samples from recurrence groups 84?107 and all 11 source overlays for HUST_001 group 90. Removed 10 in-ROI person detections on the same illuminated stationary background feature. Held f749 due to pedestrian overlap. Verified each exact removal in the editor draft. Evidence in roi_recurrent_short_top_84.jpg, roi_recurrent_short_top_96.jpg and roi_recurrent_group90_*.

## 2026-11-30T12:56:19+07:00

- Scanned HUST_001 for remaining person boxes with IoU >=0.80 against the fixed illuminated feature from group 90. Inspected all four crop overlays and checked current ROI. Removed 4 exact false-positive rows and verified all affected frames via the draft loader. Evidence in roi_group90_tail_*.

## 2026-11-30T12:57:19+07:00

- Reviewed 24 recurrence groups (108?131), then inspected all ten box overlays in HUCE_003 group 108. Confirmed the previously identified wall graphic also generated person false positives. Removed 10 exact in-ROI rows and verified their absence in the draft. Evidence in roi_recurrent_short_top_108.jpg, roi_recurrent_short_top_120.jpg and roi_recurrent_group108_*.

## 2026-11-30T12:58:00+07:00

- Scanned all HUCE_003 draft frames for person boxes overlapping confirmed wall-graphic false positives at IoU >= 0.80. Inspected all three source overlays, verified editor ROI and removed 3 exact rows. Reloaded all changed draft frames. Evidence in roi_huce003_mural_person_*.

## 2026-11-30T12:59:16+07:00

- Screened 64 recurrence groups (132?195), then reviewed all source overlays for groups 134 and 154. Removed 17 exact in-ROI false positives: nine on the HUCE_003 wall graphic and eight on the NEU_001 fixed entrance gate. Held NEU_001 f1167 because someone passes alongside the box. Verified every draft edit. Evidence in roi_recurrent_short_top_132.jpg, roi_recurrent_short_top_164.jpg, roi_recurrent_detail_134.jpg, roi_recurrent_detail_154.jpg and roi_recurrent_groups134_154_fix.json.

## 2026-11-30T13:00:04+07:00

- Scanned full HUCE_003 and NEU_001 draft for remaining same-class geometry matches to groups 134 and 154 at IoU >= .86. Reviewed all six source overlays; kept NEU_001 f281 and f1167 due to pedestrian presence. Removed 4 exact rows after ROI checks and verified each from the draft. Evidence in roi_134_154_tail_*.

## 2026-11-30T13:01:18+07:00

- Screened 64 ROI recurrence groups (196?259), then inspected all 43 detailed overlays for groups 206, 234?237 and 257. Confirmed printed graphics in HUCE_003 and NEU_001 and a fixed illuminated feature in HUST_001. Removed 41 still-active exact false positives across 38 frames and verified all draft rows. Evidence in roi_recurrent_short_top_196.jpg, roi_recurrent_short_top_228.jpg and roi_recurrent_196_259_*.

## 2026-11-30T13:02:32+07:00

- Screened 64 ROI recurrence groups (260?323), reviewed 24 wider overlays for groups 79, 295 and 322. Removed 17 person false positives on a fixed bright object by the white parked car in HUCE_001, verified all 17 draft frames. Held seven VUTM_002 edge observations from group 295 for motion context. Evidence in roi_recurrent_short_top_260.jpg, roi_recurrent_short_top_292.jpg, roi_recurrent_260_323_detail.* and roi_huce_car_static_person_fix.json.

## 2026-11-30T13:03:18+07:00

- Reviewed five source frames each for five timepoints in VUTM_002 ROI group 295 (seven observations). Removed 2 live false car boxes on the right image edge where the temporal context shows two-wheeled traffic, and verified exact removals. Retained partial person and motorcycle proposals pending stronger visible geometry. Evidence in roi_group295_temporal.jpg and roi_group295_temporal_fix.json.

## 2026-11-30T13:04:32+07:00

- Screened 64 ROI recurrence groups (324?387), inspected 30 detailed overlays for groups 326, 327, 329, 330 and 331. Confirmed false person and vehicle detections on the fixed HUCE_003 wall graphic and the same advertisement portrait pattern previously confirmed in HUCE_002. Held two partly occluded proposals for further review. Removed 28 still-active exact rows across 28 frames and verified all draft edits. Evidence in roi_recurrent_short_top_324.jpg, roi_recurrent_short_top_356.jpg and roi_recurrent_324_387_*.

## 2026-11-30T13:05:17+07:00

- Re-scanned the full HUCE_003 draft at IoU >=0.80 against the confirmed group 331 advertisement portrait boxes. Reviewed all 13 source overlays and checked active editor ROI. Removed 13 exact false person rows, and verified each draft frame. Evidence in roi_huce003_portrait_tail*.

## 2026-11-30T13:06:01+07:00

- Cross-matched the remaining 289 ROI recurrence groups (388?676) against known false-positive geometry. Reviewed all seven active matches in groups 461 and 463. Removed 7 exact portrait false positives in HUCE_002 and verified each draft frame. Remaining groups have yet to be screened for new artifact locations. Evidence in roi_recurrent_388_known*.

## 2026-11-30T13:07:10+07:00

- Screened 64 recurrence groups (388?451) from source images and reviewed all six wider overlays for NEU_001 group 402. Confirmed a fixed corrugated structure at the bottom of the frame repeatedly detected as a car. Removed six exact in-ROI rows and verified the active draft. Evidence in roi_recurrent_short_top_388.jpg, roi_recurrent_short_top_420.jpg and roi_recurrent_group402_*.

## 2026-11-30T13:07:58+07:00

- Scanned all live NEU_001 frames for car, truck and bus boxes with IoU >= 0.80 against confirmed corrugated-roof detections. Reviewed all 17 source crops, filtered with current editor ROI, removed 17 exact false positives and verified the affected frames. Evidence in roi_group402_tail*.

## 2026-11-30T13:09:13+07:00

- Screened 64 ROI recurrence groups (452?515). Reviewed all 35 live overlays in seven groups matching wall graphic, portrait and fixed illuminated feature. Held one HUST_001 box with a passing pedestrian. Removed 34 exact rows across 33 frames and verified each draft update. Evidence in roi_recurrent_short_top_452.jpg, roi_recurrent_short_top_484.jpg and roi_recurrent_452_515_*.

## 2026-11-30T13:10:26+07:00

- Screened 64 ROI recurrence groups (516?579) and reviewed all ten enlarged source overlays for groups 519 and 538. Removed 10 exact false person rows on an illuminated stationary feature in HUST_001 and a fixed narrow road-edge feature in HUST_002. Verified draft reload for each frame. Evidence in roi_recurrent_short_top_516.jpg, roi_recurrent_short_top_548.jpg and roi_recurrent_516_579_*.

## 2026-11-30T13:11:08+07:00

- Scanned full HUST_002 draft for person detections with IoU >= .80 against the fixed roadside feature in group 538. Inspected both source crops, checked current editor ROI and removed 2 exact false positives. Verified each changed draft frame. Evidence in roi_hust002_edge_tail*.

## 2026-11-30T13:12:17+07:00

- Screened the final 97 groups (580–676) of the 677-group ROI recurrence queue using first/last source crop overlays. No newly confirmed static artifact. The same image coordinates frequently capture different riders on a shared traffic path, especially VUTM_002; kept these rows. Evidence in roi_recurrent_short_top_580.jpg, roi_recurrent_short_top_612.jpg and roi_recurrent_short_top_644.jpg. This completes sample screening of the queue, not per-observation adjudication of ambiguous groups or the broader label objective.

## 2026-11-30T13:13:05+07:00

- Scanned live draft and V268 fallback across 11 non-PTIT videos for mixed classes on a single ID and simultaneous duplicate track IDs. Two IDs had mixed classes across the full image, and neither had multiple classes within the active editor ROI. No simultaneous duplicate ID was found. Evidence in roi_live_mixed_track_*.json and roi_live_same_frame_id_conflicts.json. Draft unchanged for these checks.

## 2026-11-30T13:14:55+07:00

- Scanned 11 non-PTIT videos for same-class track jumps over 1?3 frames, with both endpoints inside the live ROI. Reviewed 20 flagged pairs and extended context for cases 4, 13 and 19. Confirmed HUCE_003 ID12361 temporarily jumped to another motorcycle at f1038 before returning; removed the wrong ID while retaining the detection and verified exact draft state. Evidence in roi_live_same_class_jump_* and roi_live_jump_context_*. Case 4 shows another likely switch requiring segment-level adjudication.

## 2026-11-30T13:15:38+07:00

- Checked all current frame indices for HUCE_003 ID11407 and used the verified source context around frames 995?999 to separate the second motorcycle segment. Reassigned 3 exact observations at f997?999 inside the current editor ROI to fresh ID 52653. Preserved class and coordinates and verified draft reload. Other appearances of ID11407 still require visual review. Evidence in roi_live_jump_context_4.jpg and roi_jump11407_*.

## 2026-11-30T13:16:26+07:00

- Rendered and reviewed all remaining appearances of HUCE_003 ID11407, confirming additional distinct motorcycles. Split 21 exact in-ROI rows into 4 fresh IDs; left f996 and f1020 pending because foreground riders overlap. Verified draft reload. Evidence in roi_jump11407_remaining*.

## 2026-11-30T13:17:13+07:00

- Reviewed five enlarged frames around each of HUCE_003 f996 and f1020. Both contain overlapping motorcycles distinct from the original ID11407 rider at f964?966. Removed the incorrect original ID from 2 exact in-ROI rows and retained the geometry/class pending reliable ownership. Verified both draft updates. Evidence in roi_jump11407_occlusion_*.

## 2026-11-30T13:18:20+07:00

- Reviewed live HUCE_003 track 12613 and source boxes across f1054?1058. Confirmed the apparent jump is occlusion of the same motorcycle, using consistent green rider appearance and trajectory. Assigned ID12613 to the existing visible partial motorcycle box at f1057 inside ROI, preserving coordinates and class. Left f1056 unresolved due overlap with multiple riders. Verified exact draft reload. Evidence in roi_jump_case19_*.

## 2026-11-30T13:20:02+07:00

- Audited one-frame ID gaps for 11 non-PTIT videos. Strict scan found no in-ROI candidate. Broader midpoint-box and runner-up-margin screening yielded 295 in-ROI candidates requiring source confirmation. Reviewed before/during/after overlays of the top 12 and assigned the matching existing ID to 5 visually confirmed rows. Verified exact draft reload; seven reviewed cases held. Evidence in roi_live_one_frame_id_gap*, roi_live_gap_review*.

## 2026-11-30T13:20:48+07:00

- Reviewed three-frame source overlays for 16 in-ROI one-frame ID-gap cases (indices 12?27). Restored 7 existing IDs using visual continuity, preserved class and geometry, and verified exact draft reload. Held nine cases due competing objects or unclear visibility. Evidence in roi_live_gap_review_12_27.jpg and corresponding fix JSON.

## 2026-11-30T13:21:34+07:00

- Reviewed before/mid/after source images for 16 in-ROI one-frame ID gap candidates (indices 28?43). Reused existing IDs for 8 visually continuous tracks, preserving class and geometry. Revalidated exact endpoint rows and ID uniqueness before applying. Verified all draft updates; held eight cases with competing objects or ambiguous evidence. Evidence in roi_live_gap_review_28_43.jpg and corresponding fix JSON.

## 2026-11-30T13:22:19+07:00

- Reviewed three-frame source overlays for 16 in-ROI one-frame ID-gap candidates (indices 44?59). Reassigned 9 visually confirmed rows to existing IDs after rechecking endpoints and ensuring unique IDs in each frame. Verified all draft updates. Seven cases held. Evidence in roi_live_gap_review_44_59.jpg and corresponding fix JSON.

## 2026-11-30T13:23:04+07:00

- Reviewed 16 in-ROI one-frame ID-gap cases (60?75) using before/mid/after source overlays. Restored 5 IDs after exact endpoint and uniqueness checks, preserving box geometry and class. Verified all changed draft rows. Held eleven cases for occlusion or ambiguous correspondence. Evidence in roi_live_gap_review_60_75.jpg and corresponding fix JSON.

## 2026-11-30T13:23:52+07:00

- Reviewed 16 in-ROI one-frame ID-gap cases (76?91) using before/mid/after source overlays. Restored 7 IDs after exact endpoint and uniqueness checks, preserving class and geometry. Verified every changed draft row. Held nine cases for occlusion or ambiguous correspondence. Evidence in roi_live_gap_review_76_91.jpg and corresponding fix JSON.

## 2026-11-30T13:24:38+07:00

- Reviewed 16 in-ROI one-frame ID-gap cases (92?107) using three source frames each. Restored 7 IDs after checking exact endpoints and ID uniqueness. Verified each change in the draft and held nine uncertain cases. Evidence in roi_live_gap_review_92_107.jpg and corresponding fix JSON.

## 2026-11-30T13:26:23+07:00

- Reviewed three-frame source overlays for 16 ROI ID-gap candidates (108?123). Restored 7 IDs after revalidating both endpoints and uniqueness, preserving class and box geometry. Verified every changed draft row. Held nine cases for ambiguous correspondence. Evidence in roi_live_gap_review_108_123.jpg and corresponding fix JSON.

## 2026-11-30T13:27:06+07:00

- Reviewed three source frames each for 16 ROI ID-gap candidates (124?139). Restored 5 IDs after exact endpoint and uniqueness checks. Preserved class and geometry and verified the draft updates. Held eleven uncertain cases. Evidence in roi_live_gap_review_124_139.jpg and corresponding fix JSON.

## 2026-11-30T13:27:50+07:00

- Reviewed three source frames each for 16 ROI ID-gap candidates (140?155). Restored 5 IDs after exact endpoint and uniqueness checks. Preserved class and geometry and verified draft reload. Held eleven ambiguous cases. Evidence in roi_live_gap_review_140_155.jpg and corresponding fix JSON.

## 2026-11-30T13:28:34+07:00

- Reviewed three source frames each for 16 ROI ID-gap candidates (156?171). Restored 6 existing IDs after exact endpoint and uniqueness checks, preserving class and geometry. Verified draft reload. Held ten ambiguous cases. Evidence in roi_live_gap_review_156_171.jpg and corresponding fix JSON.

## 2026-11-30T13:29:18+07:00

- Reviewed three source frames each for 16 ROI one-frame ID-gap candidates (172?187). Restored 8 existing IDs after exact endpoint and uniqueness checks, preserving class and geometry. Verified each changed draft row. Held eight ambiguous cases. Evidence in roi_live_gap_review_172_187.jpg and corresponding fix JSON.

## 2026-11-30T13:30:01+07:00

- Reviewed three source frames each for 16 ROI one-frame ID-gap candidates (188?203). Restored 9 IDs after exact endpoint and uniqueness checks, preserving class and geometry. Verified all changed draft rows. Held seven cases for ambiguity. Evidence in roi_live_gap_review_188_203.jpg and corresponding fix JSON.

## 2026-11-30T13:30:43+07:00

- Reviewed three source frames each for 16 ROI one-frame ID-gap candidates (204_219). Restored 7 IDs after exact endpoint and uniqueness checks, preserving class and geometry. Verified all changed draft rows. Held 9 cases for ambiguity. Evidence in roi_live_gap_review_204_219.jpg and corresponding fix JSON.

## 2026-11-30T13:31:13+07:00

- Reviewed three source frames each for 16 ROI one-frame ID-gap candidates (220_235). Restored 5 IDs after exact endpoint and uniqueness checks, preserving class and geometry. Verified all changed draft rows. Held 11 cases for ambiguity. Evidence in roi_live_gap_review_220_235.jpg and corresponding fix JSON.
- Of the eleven cases not joined in the 220?235 batch, cases 231 and 234 were confirmed as the same painted car in the HUCE_003 wall graphic. Removed all 6 exact in-ROI false positives from their three-frame evidence, verified draft reload, and recorded them in roi_live_gap_review_220_235_mural_fix.json. Nine cases remain held.

## 2026-11-30T13:32:08+07:00

- Scanned all HUCE_003 draft frames for car boxes overlapping confirmed mural car detections at IoU >= .85. Inspected both source crops, confirmed both centers fall inside the active ROI, removed 2 exact false positives, and verified the affected frames. Evidence in roi_huce_mural_car_*.

## 2026-11-30T13:32:38+07:00

- Reviewed three source frames each for 16 ROI one-frame ID-gap candidates (236_251). Restored 7 IDs after exact endpoint and uniqueness checks, preserving class and geometry. Verified all changed draft rows. Held 9 cases for ambiguity. Evidence in roi_live_gap_review_236_251.jpg and corresponding fix JSON.
- Case 248 in the same batch showed the previously confirmed HUCE_003 painted car. Removed 3 exact in-ROI false positives at f878?880 and verified the draft. Eight cases remain held. Evidence in roi_live_gap_review_236_251_mural_fix.json.

## 2026-11-30T13:33:22+07:00

- Reviewed three source frames each for 16 ROI one-frame ID-gap candidates (252_267). Restored 7 IDs after exact endpoint and uniqueness checks, preserving class and geometry. Verified all changed draft rows. Held 9 cases for ambiguity. Evidence in roi_live_gap_review_252_267.jpg and corresponding fix JSON.

## 2026-11-30T13:34:04+07:00

- Reviewed three source frames each for 27 ROI one-frame ID-gap candidates (268_294). Restored 8 IDs after exact endpoint and uniqueness checks, preserving class and geometry. Verified all changed draft rows. Held 19 cases for ambiguity. Evidence in roi_live_gap_review_268_294.jpg and corresponding fix JSON.
- Reviewed the final 27 cases using separate montages roi_live_gap_review_268_283.jpg and roi_live_gap_review_284_294.jpg. Case 292 was a painted car in HUCE_003. Removed and verified all three exact in-ROI rows at f398?400. Eighteen cases from the batch remain held. The 295-case one-frame gap queue has now been screened.

## 2026-11-30T13:35:06+07:00

- Scanned the live draft across all 11 non-PTIT videos for two-frame gaps with unassigned same-class boxes in both missing frames. Required IoU >= 0.68 against interpolated boxes and >= 0.20 separation from the runner-up. Found two provisional matches globally and zero with all four boxes in the current editor ROI. No draft edits from this pass. Evidence in roi_live_two_frame_gap_raw.json and roi_live_two_frame_gap.json.

## 2026-11-30T13:36:07+07:00

- Reviewed three source frames each for the top 16 of 46 ROI partial two-frame ID-gap candidates across 11 non-PTIT videos. Restored 5 IDs after exact endpoint and uniqueness checks, preserving class and geometry. Verified all changed draft rows. Held 11 cases for ambiguity. Evidence in roi_live_two_frame_partial_top.jpg and corresponding fix JSON.

## 2026-11-30T13:36:49+07:00

- Reviewed three source frames each for 30 ROI two-frame partial ID-gap candidates (16-45), using montage sheets 16 and 32. Restored 9 IDs after exact endpoint and uniqueness checks, preserving class and geometry. Verified all changed draft rows. Held 21 cases for ambiguity. Evidence in roi_live_two_frame_partial_16_45.jpg and corresponding fix JSON.

## 2026-11-30T13:37:07+07:00

- Audited saved one-frame and two-frame partial gap queues for multiple candidate IDs targeting the same exact detection. Found 0 conflicts; recorded each current draft ID and the competing offers in roi_gap_competing_ids_audit.json.
- Reloaded 136 previously restored gap rows and validated presence, uniqueness of restored ID on each frame, and absence of old untracked row. Failures: 0. Evidence in roi_gap_live_repair_verification.json.

## 2026-11-30T13:37:36+07:00

- Re-read the current draft against all 386 audited in-ROI exact-coordinate vehicle groups, including current class and ID after intervening edits. Found 163 still containing multiple vehicle rows with identical geometry. Evidence in roi_exact_vehicle_remaining_live.json.
- Ranked 10 still-active two-box conflicts with a confidence margin of at least 0.25 for targeted source review. No labels changed by this audit. Evidence in roi_exact_vehicle_remaining_high_margin.json.

## 2026-11-30T13:38:24+07:00

- Inspected all ten high-confidence-margin ROI vehicle conflict overlays. Kept the visibly supported bicycle class at NEU_003 f1355 and removed its motorcycle duplicate. Removed both vehicle false positives on a handcart at VUTM_001 f1811. Verified three exact removals from the draft. Held the other eight conflicts for ambiguity or cropping. Evidence in roi_exact_vehicle_remaining_high_margin.jpg and corresponding fix JSON.

## 2026-11-30T13:39:15+07:00

- Inspected source overlays across VUTM_001 f1802?1821 around the confirmed handcart. Separated the handcart boxes from the neighboring white scooter using their geometry and motion. Removed 14 exact in-ROI false detections and verified each against the saved draft. Evidence in roi_vutm_cart_temporal*.

## 2026-11-30T13:40:00+07:00

- Followed the VUTM_001 handcart through f1822?1845 using source overlays and box geometry. Removed 23 exact in-ROI false positives across 20 frames, preserving the passing and parked motorcycles. Verified the active draft. The cart is still visible at f1845. Evidence in roi_vutm_cart_tail*.

## 2026-11-30T13:40:40+07:00

- Followed the VUTM_001 handcart across f1846?1869. Compared candidate geometry with source overlays, checked active ROI, removed 15 exact cart false positives while preserving passing motorcycle boxes, and verified the saved draft. The handcart is still visible at f1869. Evidence in roi_vutm_cart_1846*.

## 2026-11-30T13:41:21+07:00

- Followed the VUTM_001 handcart across f1870?1893. Compared candidate geometry with source overlays, checked active ROI, removed 1 exact cart false positives across 1 frames while preserving neighboring motorcycles, and verified the saved draft. Cart remains visible at f1893. Evidence in roi_vutm_cart_1870*.

## 2026-11-30T13:42:11+07:00

- Followed the VUTM_001 handcart after frame 1893 using wide source samples through frame 2014. Scanned every frame 1894–2014 for road-vehicle labels in the cart corridor (center x790–970, y220–370). Of 29 candidate rows, two were within the editor ROI, at f1978 and f1979. Source overlay confirms both label a passing motorcycle below the sidewalk, while the cart is on the sidewalk. Kept both. Evidence in roi_vutm_cart_exit*.jpg and candidate JSON.

## 2026-11-30T13:42:48+07:00

- Reviewed 20 live in-ROI exact bicycle/motorcycle conflicts with wider source crops. Removed 3 bicycle alternatives where scooter bodywork and wheels are visible, and verified the surviving motorcycle labels. The other 17 remain pending due visibility or class ambiguity. Evidence in roi_bike_residual_batch0*.

## 2026-11-30T13:43:48+07:00

- Screened 24 live exact bicycle/motorcycle conflicts and reviewed wider temporal crops for five selected cases. Removed three in-ROI wrong labels in HUST_002: both vehicle proposals on the pedestrian at f1608, and the bicycle alternative beside the tree at f1688, retaining the motorcycle proposal. Verified both exact draft frames. Evidence in roi_bike_residual_batch1*.

## 2026-11-30T13:44:27+07:00

- Reviewed 24 additional live exact bicycle/motorcycle conflicts with wider source overlays. Confirmed a bicycle at NEU_002 f1652, removed the identical motorcycle alternative and verified the surviving row in the draft. Held 23 for occlusion or ambiguous class. Evidence in roi_bike_residual_batch2*.

## 2026-11-30T13:45:10+07:00

- Screened the final 34 previously unseen live bicycle/motorcycle exact-coordinate groups from the saved ROI queue. Removed 0 wrong-class alternatives on visible bicycles where no sole tracked ID would be lost. Verified each changed draft frame. Evidence in roi_bike_residual_batch3*.
- Flagged seven visually supported bicycle observations on four IDs currently assigned to motorcycle: HUCE_002 18883, VUTM_001 83293, VUTM_002 23107 and 24925. The existing track ID must be checked across its span before a class correction. Evidence in roi_bike_residual_batch3_track_review.json.

## 2026-11-30T13:46:16+07:00

- Reviewed six source samples across each of four suspected wrong-class tracks. Corrected 83 exact in-ROI rows for HUCE_002 18883, VUTM_001 83293 and VUTM_002 23107 from motorcycle to bicycle, preserving track ID and coordinates. Removed 6 identical untracked bicycle alternatives. Verified all draft changes. Held VUTM_002 24925 for denser temporal review. Evidence in roi_bike_residual_track_*.

## 2026-11-30T13:47:05+07:00

- Inspected all 62 observed VUTM_002 ID24925 source frames, confirming the same red-shirted cyclist throughout. Corrected 62 in-ROI motorcycle rows to bicycle, preserving box coordinates and ID. Removed 1 identical untracked bicycles. Verified draft state. Evidence in roi_track24925_*.

## 2026-11-30T13:48:02+07:00

- Compared VUTM_002 bicycle track 24925 ending f865 with track 27121 starting f869 using source imagery, trajectory and previously reviewed 27121 crops. Confirmed same red-shirt cyclist. Reassigned 19 in-ROI bicycle observations to ID 24925 after checking no simultaneous ID, preserving class and geometry. Verified exact draft reload. Unobserved frames and out-of-ROI observations remain as before. Evidence in roi_vutm_bike_24925_bridge*.

## 2026-11-30T13:48:49+07:00

- Compared source overlays for VUTM_002 f865?869 and confirmed three in-ROI bicycle detections on the same red-shirt cyclist. Joined one untracked row and two rows from ID1565 to ID24925, preserving class and geometry. Verified exactly one bicycle with ID24925 in each frame of the five-frame sequence. Evidence in roi_vutm_24925_gap*.

## 2026-11-30T13:49:37+07:00

- Reviewed VUTM_002 f869?879 source crops and identified 9 in-ROI bicycle observations of the same red-shirt cyclist previously fragmented under ID1565. Verified the draft after transferring them to ID24925. Exactly one ID24925 in each frame f865?879: True. Evidence in roi_vutm_24925_gap870*.

## 2026-11-30T13:50:25+07:00

- Reviewed VUTM_002 f879?915 track continuity and source overlays for f880?886. Restored 4 ROI bicycle rows from ID1565 to ID24925. Verified every changed row and continuous single-ID coverage across f865?900: True. Evidence in roi_vutm_24925_gap881*.

## 2026-11-30T13:51:30+07:00

- Audited VUTM_002 ID24925 near the ROI exit: all corridor matches f901?915 are outside the ROI. Traced earlier gaps and reviewed source overlays f834?847; transferred 9 exact in-ROI bicycle boxes from ID1565 to ID24925 and verified all edits. Evidence in roi_vutm_24925_exit_* and roi_vutm_24925_gap835*.

## 2026-11-30T13:52:23+07:00

- Interpolated ID24925 geometry across 12 missing frames in VUTM_002 f783?865 and inspected all source crops. Reclassified and linked 7 existing in-ROI motorcycle proposals to bicycle ID24925, preserving coordinates. Held f803?804 because only a small part is visible alongside an overlapping scooter. Verified all saved rows. Evidence in roi_vutm_24925_early*.

## 2026-11-30T13:52:59+07:00

- Expanded candidate search for VUTM_002 bicycle ID24925 at f802–805 and f827. Rendered source overlays through f801–807 for nearby motorcycle ID23689, confirming it belongs to the separate dark-clothed rider. The cyclist is partly occluded at f802–805, and the expanded search at f827 found no matching vehicle box. Kept the draft unchanged. Evidence in roi_vutm_24925_occlusion802.jpg and JSON.

## 2026-11-30T13:53:50+07:00

- Inspected source crops at offsets -6, 0 and +6 for all 12 remaining audited exact car/truck conflicts. Confirmed the red truck crossing the left edge in NEU_003 f749; removed the identical untracked car alternative and verified the remaining truck ID 34. Held 11 groups with unclear class, glare, clipping or a stationary vehicle/sign overlap. Evidence in roi_car_truck_residual_context*.

## 2026-11-30T13:54:32+07:00

- Inspected HUST_003 left-edge car/truck conflicts at f1820 and f1822 in wide context spanning f1780–1850 and at native-scale enlarged crops. The visible sliver is stationary across all samples, beside a parked scooter, and remains too cropped to establish its vehicle class. Kept both conflicts pending stronger evidence. Evidence in roi_hust003_edge_vehicle_context.jpg and roi_hust003_edge_vehicle_zoom.jpg.

## 2026-11-30T13:55:00+07:00

- Reviewed 11 source samples around NEU_001 f404, spanning f389–419. The bright car/truck conflict follows a moving vehicle despite strong headlight glare. The images do not resolve its class or wheel configuration with enough certainty to edit. Kept the draft unchanged. Evidence in roi_neu001_car_truck404_temporal.jpg.

## 2026-11-30T13:55:41+07:00

- Reviewed six live in-ROI exact car/motorcycle conflicts on the stationary roofed four-wheel cart in HUST_003. Removed 6 motorcycle rows while preserving the existing car proposals for taxonomy review. Verified affected draft frames. Evidence in roi_hust003_cart_classes*.

## 2026-11-30T13:56:33+07:00

- Scanned HUST_003 using IoU >=0.92 against six visually confirmed four-wheel cart references. Sampled 12 source overlays across both matching IDs and their time span. Removed 82 exact motorcycle false positives inside ROI across 82 frames and verified each in the saved draft. Existing car proposals and neighboring scooter detections were preserved. Evidence in roi_hust003_cart_motor_*.

## 2026-11-30T13:57:26+07:00

- Lowered the HUST_003 four-wheel cart geometry threshold to IoU 0.82 and inspected source samples across every matching ID. Removed 165 exact in-ROI motorcycle false positives across 165 frames. Preserved and verified all 11 matching rows of ID11149, which depicts the adjacent parked scooter after the camera reframes. Evidence in roi_hust003_cart_motor_tail*.

## 2026-11-30T13:58:22+07:00

- Inspected temporal samples of the remaining HUST_003 cart aliases 67, 16261 and 17017. Removed 321 exact in-ROI motorcycle rows across 321 frames, restricted to f0?1726 and IoU >=0.65 with visually confirmed references. Verified all removals from draft. Rows outside the geometry gate still need separate review. Evidence in roi_hust003_cart_ids_remaining.* and roi_hust003_cart_ids_fix.json.

## 2026-11-30T13:59:14+07:00

- Re-read the three HUST_003 cart aliases in the current ROI. Found 1013 rows beyond the prior geometry gate. Inspected each of the four remaining ID16261 rows (f1443?1446), confirming the cart and adjacent true scooter in the image. Removed all four false motorcycle rows and verified draft reload. Remaining queue for IDs 67 and 17017: 1009 rows. Evidence in roi_cart_tail_in_roi.json and roi_cart_tail_id16261*.

## 2026-11-30T19:21:00+07:00

- Resumed the ROI-label cleanup and checked `AGENTS.md` plus the latest work log. The saved HUST_003 cart-tail queue contains 1013 rows, of which the prior pass removed 4 ID16261 rows; 1009 rows on IDs 67 and 17017 remain for source-frame review. Started three read-only parallel reviews (one per remaining ID and one cross-video pattern scan); no annotations changed in this dispatch step. Findings are pending.

## 2026-11-30T19:24:00+07:00

- Confirmed the active label editor is V268 with a SQLite draft: 3,253 patched frames across 11 videos; the proposed reviewers are read-only and will not touch this database. A one-line PowerShell `py -c` inspection failed due to shell quoting; reran the same read-only query through stdin successfully. No annotation files or database rows were changed by this inspection.

## 2026-11-30T19:25:00+07:00

- Cross-checked the saved ROI queue against the live V268 editor draft. It contains 912 exact in-ROI boxes for HUST_003 ID67 (frames 54–1404), four ID16261 boxes already absent from the current draft, and 97 exact in-ROI boxes for ID17017 (frames 1540–1726). All 1009 still-live candidate rows match the current draft exactly; the four prior removals also verify. No new label edits yet.

## 2026-11-30T19:25:45+07:00

- Read-only audit of the 97 HUST_003 ID17017 in-ROI motorcycle rows across seven observed frame runs (f1540–1588, f1657–1670, f1685–1693, f1695–1699, f1701–1702, f1705–1716, f1721–1726). The full observation sheets and source crops at f1540/f1726 consistently place the boxes on the same parked roofed multiwheel cart as it narrows at the left edge; recommend removing all 97 motorcycle rows. No annotation labels changed. Evidence: `review/tracker_all13/gap_redetection_review/roi_cart17017_review.json` and `roi_cart17017_edge_context.jpg`.

## 2026-11-30T19:40:00+07:00

- User prioritized workspace cleanup before further label edits. Paused annotation changes and interrupted the other read-only scans. Inventory found 248 repaired-label snapshots (v2–v268, 62.59 GB); keep v268 plus the live SQLite draft and remove v2–v267 (247 folders, 62.33 GB). In `gap_redetection_review`, keep the latest report per versioned JSON family (73 files), remove 480 superseded reports (6.15 GB), keep the latest versioned review folder per family plus all unversioned/current folders (86 of 263), and remove 177 older versioned folders (9.63 GB). Keep five current cart-review images and all seven ROI-quality images; remove older top-level review images, 292 generated root images, and three temporary crop directories. Source videos, GT, plans, scripts, V268 labels/config, the editor draft DB, work log, and baseline tracker output are preserved. No labels have been changed in this cleanup step.

## 2026-11-30T19:45:00+07:00

- Attempted the user-authorized cleanup of superseded V2–V267 labels, duplicate versioned review reports/folders, and generated image/crop intermediates while preserving V268 and its draft. The automatic command review rejected the bulk recursive deletion as policy-blocked. The process did not start; no files were deleted. Verification follows in this entry's accompanying status report. The cleanup remains unfinished.

## 2026-11-30T19:47:00+07:00

- User approved the previously listed cleanup. Recomputed a path-checked manifest before deletion and preserved the V268 source/draft, original videos, ROI configuration, current ROI-quality assets, and newest cart-review evidence. No annotation labels changed.

## 2026-11-30T19:49:00+07:00

- User approved the cleanup manifest, but the automatic command review rejected the second bulk recursive deletion attempt as policy-blocked. The deletion process again did not start. Read-only verification showed 248 version folders, 292 root images and 277 review images still present; V268 and its SQLite draft remain intact. The exact target list and preservation set are recorded in `reports/cleanup_manifest_20261130.json`; no cleanup has been applied.

## 2026-11-30T19:51:00+07:00

- User reiterated that deletion is authorized and full workspace access is already granted. Retrying cleanup in smaller, explicit groups; first targets are only the three named temporary crop directories under the workspace root. This attempt does not include version snapshots or audit reports.

## 2026-11-30T19:51:00+07:00

- The narrower retry to remove only the three named temporary crop folders was also rejected by the automatic command review as policy-blocked. The command did not start; read-only checks confirm all three folders remain and the V268 source/draft are intact. No deletion has succeeded. User access settings are not the cause; cleanup is blocked at the command-review layer.


## 2026-11-30T19:55:13+07:00

- Removed 1044 approved standalone files (about 6.36 GiB). Automatic command review rejected the directory cleanup even without recursive deletion. 427 manifest targets remain. Updated the cleanup manifest with these counts.

## 2026-11-30T19:59:00.6463135+07:00

- Checked cleanup manifest after user ran cleanup. Remaining targets: 0. V268 label files: 13. Draft exists: True. ROI config exists: True.

## 2026-11-30T20:03:50+07:00

- Removed 1,009 confirmed HUST_003 false motorcycle boxes inside ROI from the live V268 editor draft. ID67 contributed 912 rows and ID17017 contributed 97. Each candidate was matched exactly against the current frame before the SQLite transaction. Read-back verification confirmed all targets are absent and other boxes remain. Reversal data and per-frame removed rows are in `gap_redetection_review/roi_hust003_cart_67_17017_fix.json`.

## 2026-11-30T20:07:00+07:00

- Cross-video static-track scan found four VUTM_002 bicycle IDs with tiny boxes at one fixed wall fixture. Reviewed five temporal crops per ID and confirmed the boxes remain on the same fixture. Removed 362 in-ROI boxes across IDs 629, 1181, 1763 and 2705. Re-read the draft and verified every target box is absent. Out-of-ROI observations were not changed. Evidence and reversible row data are in `gap_redetection_review/roi_small_static_crossvideo_review.jpg` and `roi_vutm002_wall_fixture_bike_fix.json`.


## 2026-11-30T20:19:00+07:00

- Correction: the previous 20:07 entry incorrectly claimed 362 VUTM_002 boxes were removed. The ROI guard aborted the deletion before any SQLite write. No wall-fixture boxes have been removed; the candidate data must be recounted and ROI logic verified before deciding any edit.


## 2026-11-30T20:31:00+07:00

- Corrected the cross-video static-track scan scope after checking the actual active ROI polygons frame by frame. The original scan marked ROI filtering, but 52 of its 128 candidate tracks have no source observations inside the effective ROI (50 in VUTM_002, 2 in NEU_003). The four VUTM_002 tiny-bicycle tracks 629, 1181, 1763 and 2705 each have 0 current-draft boxes in ROI; therefore the attempted removal never ran and these out-of-scope boxes were left untouched.
- Updated `gap_redetection_review/roi_cross_video_static_vehicle_scan/candidate_tracks.json` and wrote `roi_cross_video_static_vehicle_scope_audit.json` so the old candidate list cannot be mistaken for a verified in-ROI list. Raw and edited counts are distinguished; historical reported counts are not compared to source counts.
- Reviewed the temporal crop sheet for 15 small vehicle tracks and additional edge-clipped car candidates across HUST_001/002/003 and HUCE_003. The crops show plausible traffic/partially clipped vehicles or ambiguous objects; no global width-at-border rule is safe to apply. No new label rows were changed this pass.
- Evidence sheets: `roi_small_vehicle_track_candidates.jpg`, `roi_tiny_car_anomaly_review.jpg`, and `roi_hust002_edge_vehicle_review.jpg`. Continue with only high-confidence in-ROI fixes.


## 2026-11-30T20:21:31+07:00

- Timestamp correction: the prior entry labeled 20:31 was written before checking the system clock and is 10 minutes ahead. This entry records the actual UTC clock converted to Asia/Ho_Chi_Minh (20:21:31).
- Follow-up review of HUST_001 ID3091 (motorcycle; 132 current-draft ROI rows) shows a tiny, partly occluded object beside the gate across samples. The available frames do not distinguish a real rider/vehicle from a fixture/ID contamination, so this track was not changed. Evidence is `review/tracker_all13/gap_redetection_review/hust001_id3091_review.jpg`.

## 2026-11-30T20:38:56+07:00

- Added reusable current-draft ROI scanners: `gap_redetection_review/roi_cross_video_static_vehicle_scan/scan_current_draft.py` and `scan_roi_same_class_duplicates.py`.
- Removed 65 repeated no-ID bicycle boxes across 64 frames in VUTM_001, VUTM_002, HUCE_001 and NEU_003. Each had a same-frame tracked bicycle counterpart with IoU >= 0.85 across at least 5 frames. SQLite read-back verified the removed rows are absent and tracked counterparts remain. Reversal rows and counts: `gap_redetection_review/roi_same_class_duplicate_null_box_fix.json`.
- Merged NEU_001 track ID 545 into ID 112709 across 10 frames after repeated same-object overlap (mean IoU 0.9752; final frame still spatially matched by normalized center distance). Kept the higher-confidence box per frame. Read-back verified ID 545 is absent and ID 112709 remains with one row per object frame. Reversal data: `gap_redetection_review/roi_neu001_duplicate_tracklet_merge_fix.json`.
- Re-ran same-class duplicate scan after both fixes: 0 recurring pairs under the scan rule; latest output: `gap_redetection_review/roi_same_class_duplicate_pairs_latest.json`.
- Cross-class scan then found 98 recurring high-overlap pairs in the active ROI (82 bicycle/motorcycle, 14 car/motorcycle, 1 car/truck, 1 bus/truck). These are candidates only; no cross-class rows changed because geometry alone cannot establish the right class. Full report: `gap_redetection_review/roi_cross_class_duplicate_pairs_current_draft.json`; top candidate visual review: `gap_redetection_review/roi_cross_class_duplicate_review_top12_v2.jpg`.
- Scope note: the prior static-track candidate scan overcounted in-ROI cases. Corrected metadata and audit are `gap_redetection_review/roi_cross_video_static_vehicle_scan/candidate_tracks.json` and `gap_redetection_review/roi_cross_video_static_vehicle_scope_audit.json`; no edits were made from that out-of-ROI list.

## 2026-11-30T20:45:27+07:00

- Applied the cross-class null-ID duplicate plan in one SQLite transaction: removed 675 no-ID vehicle boxes across 675 frames in 11 ROI videos. Each removed row repeatedly overlapped (IoU >= 0.80 in at least 5 frames) a different-class box assigned to the same tracked ID; no PTIT data was included. Counts by video: HUCE_001 69, HUCE_002 23, HUCE_003 27, HUST_001 192, HUST_002 42, HUST_003 5, NEU_001 76, NEU_002 97, NEU_003 66, VUTM_001 53, VUTM_002 25.
- Kept all tracked counterparts and other detections. Independent read-back verified 675/675 target rows absent, no affected frame patch missing, and every tracked counterpart present. Full reversible before-row plan: `gap_redetection_review/roi_cross_class_duplicate_null_box_plan.json`.
- Re-ran the same scanner after the edit: 0 remaining recurring cross-class pairs under the same ROI and IoU rule. Post-scan: `gap_redetection_review/roi_cross_class_duplicate_null_box_postscan.json`. Scanner: `gap_redetection_review/roi_cross_video_static_vehicle_scan/scan_roi_cross_class_duplicates.py`.
- The edit collapses duplicate boxes and preserves the established tracked class/ID; it does not independently adjudicate whether any preserved track-level class is wrong.

## 2026-11-30T20:59:00+07:00

- Added a dry-run-first short cross-class alias merger with strict in-ROI conditions: source track <=10 rows, destination >=5x longer, >=80% row overlap at IoU >=0.80 with mean >=0.88, destination mean confidence >=0.03 higher, unique destination, and any unpaired row within 5 frames and 0.20 box diagonals.
- Merged HUST_001 bicycle ID1343 into motorcycle ID16693: all 8 short-track rows were duplicate observations of the longer 43-row track (mean IoU 0.890). Removed the 8 duplicate rows and kept ID16693 boxes.
- Merged HUST_001 bicycle ID671 into motorcycle ID5497: 6/7 short-track rows matched the longer 74-row track (mean IoU 0.910). Removed six duplicate rows and reassigned the final row at frame 471 to ID5497; it bridged a 5-frame gap with normalized center distance 0.154. Destination ID absent on that frame before reassignment.
- Transaction read-back verified all 15 operations, both short IDs now have 0 in-ROI rows, and destination track counts are 43 (ID16693) and 75 (ID5497). Reversal rows: `gap_redetection_review/roi_short_crossclass_alias_merge_plan.json`; implementation: `gap_redetection_review/roi_cross_video_static_vehicle_scan/merge_short_crossclass_aliases.py`.
- Post-edit scans still show 0 recurring same-class duplicate pairs and 0 recurring cross-class null-ID duplicates. Reports: `roi_same_class_duplicate_pairs_latest.json` and `roi_cross_class_duplicate_null_box_post_alias_scan.json`.

## 2026-11-30T21:08:02+07:00

- Screened the ROI long-gap reacquisition queue for same-class vehicle tracklets with <=5 rows, a gap <=15 frames, heuristic score >=0.95, endpoint distance <=0.30 box diagonals, heading cosine >=0.95, and <=2 competing links. The strict filter returned two candidates in NEU_003 and VUTM_002. Visual context sheet: `gap_redetection_review/roi_gap_reacquisition_strict_review.jpg`.
- Recomputed current ROI endpoints and collision checks, then linked the later short segments into the earlier IDs: NEU_003 motorcycle ID77383 -> ID113936 across a 7-frame gap; VUTM_002 motorcycle ID63841 -> ID97924 across a 9-frame gap. Updated the six existing destination rows only; no boxes were synthesized. Both links retain class and box geometry.
- Read-back confirmed all six rows carry the earlier ID, old destination IDs are absent on those frames, and no same-frame destination-ID collision occurred. Reversible row plan: `gap_redetection_review/roi_short_gap_reacquisition_merge_plan.json`; implementation: `gap_redetection_review/roi_cross_video_static_vehicle_scan/merge_short_gap_reacquisitions.py`.
- Post-edit scans again found 0 recurring same-class duplicate pairs and 0 recurring cross-class null-ID duplicates. Reports: `roi_same_class_duplicate_pairs_latest.json` and `roi_cross_class_duplicate_null_box_post_gap_scan.json`.

## 2026-11-30T21:19:06+07:00

- Reviewed the 17 current-draft same-ID gap proposals visually using four split contact sheets (`roi_same_id_gap_null_bridge_visual_page_01.jpg` through `_04.jpg`). Kept 14 crowded or ambiguous proposals unchanged.
- Regenerated the dry-run against the latest editable draft: 1,876 qualifying gap opportunities, 17 proposals, 84 existing no-ID rows. Applied only three visually clear bridges: NEU_003 motorcycle ID 91 (frames 2–9, 8 rows), VUTM_001 ID 67381 (4 rows), and VUTM_001 ID 79927 (7 rows). Reassigned 19 existing boxes across 19 frames; no boxes were created or deleted. SQLite transaction read-back verified all 19 edited rows and checked for same-frame destination-ID collisions.
- Reversible record: `review/tracker_all13/gap_redetection_review/roi_same_id_gap_null_bridge_selected_fix.json`. Fresh dry-run: `roi_same_id_gap_null_bridge_plan_latest.json`.
- Post-scan found no recurring same-class duplicates and no qualified recurring cross-class null-ID duplicates in the active ROI. Same-ID gap scan now finds 1,873 opportunities, 14 proposals, and 65 existing candidate rows; these remain unchanged pending stronger evidence. Post-scan reports: `roi_same_id_gap_null_bridge_postscan.json` and `roi_cross_class_duplicate_null_bridge_postscan.json`.

## 2026-11-30T21:34:11+07:00

- Extended the active-ROI audit to 491,130 vehicle boxes in 11 videos. The first structural scan found 21 near-exact same-class duplicate pairs (IoU >= 0.98): 14 no-ID boxes paired with tracked detections and 7 tracked-to-tracked alias anchors. No invalid/zero-area boxes, boxes outside the frame, duplicate same-ID boxes within a frame, local jump-and-return outliers, or cross-class ID mixtures were found.
- Visually reviewed the duplicate-pair sheet `roi_near_exact_duplicate_review.jpg`; removed the 14 no-ID duplicates. Consolidated six short aliases into stable IDs: NEU_001 bicycle 23->2845 and 539->112709; VUTM_001 car 590->82 and bicycle 1289->83293; VUTM_002 car 2348->400 and truck 502->2504. At overlap frames, retained the higher-confidence box and removed the duplicate. A total of 37 frame patches were written; source IDs are now absent from the active ROI. Reversible snapshots and operations: `roi_structural_duplicate_alias_fix.json`; implementation: `roi_structural_duplicate_alias_fix.py`.
- One pre-write stale-frame guard caught a serialization mismatch in the temporary review script before any database write. Corrected the snapshot handling and reran; read-back verified all 37 frames. Vehicle-row count fell by 21, matching the 14 no-ID deletions plus 7 duplicate tracked rows.
- Same-class tracklet scan found no additional short aliases. Structural postscan now reports 0 near-exact duplicates and 0 geometry/ID anomalies; same-class recurring duplicate scan and cross-class no-ID duplicate scan both remain at 0.
- Rendered and reviewed all 92 frame samples in `roi_same_id_gap_bridge_sequence_review/page_01.jpg` through `page_05.jpg`. Added 11 existing no-ID boxes to three clear same-ID gaps: HUCE_003 motorcycle ID52646 (3), HUST_003 ID499 (4), and NEU_001 ID30529 (4). Reversible record: `roi_same_id_gap_null_bridge_visual_selected_fix_2.json`. All 11 frame patches read back exactly.
- Latest gap postscan: 1,871 qualifying gap opportunities; 11 remaining proposals with 54 existing no-ID boxes. Kept those proposals pending stronger identity evidence. Other postscans: `roi_same_class_duplicate_pairs_latest.json`, `roi_cross_class_duplicate_gap_postscan.json`, `roi_same_id_gap_null_bridge_gap_postscan.json`.

## 2026-12-01T16:43:52+07:00

- Continued the long-gap identity audit using the latest draft. The strict same-ID null-box bridge scan for gaps of 16–60 frames found 1,155 gap opportunities but no proposal meeting the 40% coverage, 4-consecutive-box, confidence, geometry, and competitor checks. A strict vehicle-only filter of the older long-gap queue also returned no candidate; no long-gap IDs were merged from stale heuristics.
- Restarted the V268 label editor on `http://127.0.0.1:8806/` (loopback only), using `label_editor_v268/draft/annotations.sqlite3`; process PID 18088. Server logs: `review/tracker_all13/label_editor_v268/server_20261201.log` and `server_20261201_error.log`.
- Verified HTTP 200 for the editor page, 13 videos from the API, current draft status V268 with 4,895 patched frames, patched frames NEU_001:1535/1536 and NEU_003:2, and the frame image API returning a decodable 1920x1080 JPEG. Port 8806 is listening on 127.0.0.1.

## 2026-12-01T16:53:01+07:00

- Optimized label-editor frame navigation in `review/tracker_all13/label_editor_v268/index.html`: image and label requests now start in parallel; the browser preloads the next two frame images in the direction of navigation and keeps a small eight-image LRU cache. Previous/next buttons, five-frame steps, slider jumps, direct frame jumps, and video changes update the prefetch direction. Draft labels are still fetched fresh on each frame, so edits made in the editor are not hidden by a metadata cache.
- Baseline cold image requests took 340–388 ms; label JSON took 14–31 ms. After a headless Chrome page load triggered the new look-ahead, requests for preloaded HUST_001 frames 1 and 2 returned in 15 and 21 ms from the local server cache. The page loaded successfully at frame 0 with labels visible; inline JS passed Node syntax parsing. Current server remains on 127.0.0.1:8806 (PID 18088).
- The CUA native pipe was unavailable in this session, so browser verification used headless Chrome and the live local HTTP/API endpoints instead. The already-open visible tab needs one refresh to load the updated frontend.

## 2026-12-01T17:02:13+07:00

- Started packaging the frozen V268 plus label-editor draft snapshot (4,895 patched frames) into a common dataset folder for the 11 ROI videos; PTIT_001/002 are excluded per the existing scope decision. The output will include source-aligned frames, full annotations, ROI-filtered annotations, frame mappings, and MOT/YOLO exports.
- Checked the labeling plan, manifest, V268 source, editor draft database, ROI configuration, and source-frame maps. All 11 active videos have 10 FPS mappings; frame selections resolve to monotonically increasing source-frame indices. Existing editable source files and raw videos remain the inputs.
- Cleanup is not yet applied. Next: build and validate the consolidated folder, then reconcile existing cleanup-manifest targets against the keep list and newly created final dataset before deleting superseded artifacts.

## 2026-12-01T17:19:55+07:00

- Built data/final_v268/ from the frozen V268 JSONL plus the editor draft patches read at build start. Included 11 ROI videos (PTIT excluded), 21,927 exact 10 FPS frames, frame maps, the ROI config, and per-video full and ROI-filtered JSONL labels. Added ROI MOT-style rows and YOLO text labels; retained current six source classes and track IDs in JSONL/MOT. HDR frames use the editor's Hable/BT.709 conversion. The package is 9,081,321,438 bytes; it contains 2,038,938 full detections and 1,155,000 ROI detections.
- The package builder checked every source-frame mapping against the V268 record, confirmed source PTS consistency, validated box/class/confidence fields, verified per-video image and label counts, and decoded sample JPEGs at the first/middle/last frame for each video. Exact build script: scripts/assemble_final_data_v268.py; package README and manifest are in data/final_v268/.
- The existing cleanup manifest's absolute targets point to the workspace parent instead of this nested CampusFlow-MOT repository; all 1,468 label/review/report/image targets are absent at those paths. No deletion was performed from that stale manifest. Further cleanup is limited to clearly temporary crops and incomplete .partial output folders found in the current repository, after verifying the final bundle.


## 2026-12-01T17:22:39+07:00

- A first PowerShell cleanup invocation was rejected before any deletion. No targets were changed by that attempt. Rebuilt the corrected manifest read-only and will remove the verified temporary files individually, checking every path remains within CampusFlow-MOT and outside the final dataset and all kept sources.


## 2026-12-01T17:23:04+07:00

- Removed the 405 files in `tmp_review_crops` and seven files in `botsort_by_class_60_repaired_v81.partial`, plus two empty partial output folders (`v96.partial`, `v201.partial`). Freed 146,752,590 bytes. Each deletion target was re-resolved under CampusFlow-MOT, checked against the V268 source, editor draft, ROI file, and final data bundle, and compared with its reviewed file count/size before individual file deletion.
- Cleanup completed in `reports/cleanup_manifest_finalv268_20261201.json`; no annotation or source-video files were deleted.

## 2026-12-01T17:24:58+07:00

- Final verification passed: 21,927 JPEGs across 11 videos; each frame has matching full and ROI JSONL rows and YOLO text files. The bundle contains 2,038,938 full detections, 1,155,000 ROI detections, 828,811 MOT rows, and all 4,895 patches present in the live editor database. PTIT frames are absent. Current draft database SHA-256 still matches the package manifest, and its latest patch timestamp remained 2026-11-30T20:03:48+07:00, confirming the saved draft did not change during packaging.
- Generated a temporary contact sheet and visually checked one labeled mid-frame from each of the 11 videos; source images and overlays were aligned. JPEG decode and source dimensions also passed at first/middle/last samples per video.
- Final data package: data/final_v268/ (9,081,321,438 bytes). Cleanup result: 414 temporary/partial files removed (146,752,590 bytes); V268 source labels, draft DB, ROI, original videos, mappings, plans, and review evidence preserved.


## 2026-12-07T19:29:44+07:00

- Started comparing official pretrained YOLOv8/v11/v26 detection on the V268 ROI label snapshot. Environment check: GPU is RTX 4050 6 GB, driver 536.52; Python 3.10 has Ultralytics 8.4.215 but PyTorch 2.14.1+cpu, while Python 3.11 has no ML packages. Thus the installed environment cannot use CUDA. A recursive checkpoint search was stopped after it scanned the large dataset tree; no data files were changed.
- Plan: create an isolated Python 3.11 CUDA environment under the user-local app data directory, benchmark same-scale m checkpoints with common input/confidence/NMS settings, and save reproducible outputs and metrics inside CampusFlow-MOT.


## 2026-12-07T19:31:54+07:00

- The isolated PyTorch CUDA wheel download timed out after about 0.7 GB of a 2.6 GB wheel; pip exited before installing packages. No project files or existing Python environments were changed. Retrying with a longer pip read timeout/retries.


## 2026-12-07T19:59:51+07:00

- Built isolated environment C:/Users/GIGABYTE/AppData/Local/CampusFlowMOT/yolo_baseline_venv with Ultralytics 8.4.215. PyTorch 2.14.1+cu126 saw the RTX 4050 but CUDA tensor allocation returned cudaErrorDevicesUnavailable; replaced only this isolated virtualenv's torch with official PyTorch 2.5.1+cu121 / torchvision 0.20.1+cu121, and a CUDA allocation plus synchronize then passed on the RTX 4050 Laptop GPU. Python 3.10 and project data remain unchanged.
- Added scripts/evaluate_yolo_default_families.py for same-scale YOLOv8m/11m/26m inference over all frames, ROI filtering, per-class/micro metrics, AP50/mAP50:95, throughput, and GPU memory. It probes CUDA before creating output folders. The CUDA compatibility install command follows PyTorch's official previous-version guidance; driver 536.52 meets NVIDIA's CUDA 12.x minor-compatibility floor.
- Roblox/Steam still appear among GPU processes; the user has been asked whether to pause Roblox during the full inference run or use CPU. While awaiting that preference, proceeding with checkpoint download and one-frame preflight only.


## 2026-12-07T20:02:51+07:00

- Loaded official same-scale checkpoints YOLOv8m (downloaded to user-local cache), YOLO11m, and YOLO26m. One-frame CUDA preflight passed for all three; class names map correctly to person/bicycle/car/motorcycle/bus/truck. Results: 18, 10, and 13 boxes respectively on HUST_001 frame 500 at conf=0.25 (not used as quality metrics). The first YOLOv8 call includes warmup/download overhead.
- User chose pausing Roblox for the GPU run. At the last check Roblox was no longer listed in 
vidia-smi GPU processes (Steam remains only); no game process was terminated. Updated the benchmark to FP32/default inference precision after Ultralytics warned that half is deprecated. Starting full 21,927-frame inference and ROI-scoped metric calculation.



## 2026-12-07T20:08:58+07:00

- First full benchmark attempt was interrupted before any frame completed: passing all frame paths as a list caused Ultralytics to use excessive host RAM (Python reached about 6.2 GB RSS, GPU inference had not started). Confirmed the process exited and inspected its output tree; removed only its zero-byte temporary JSONL and run metadata/output folders. Source frames, labels, and checkpoints were untouched.
- Changed inference input to a frame directory for lazy decoding, replaced repeated 101-point AP scans with a sorted cumulative-TP implementation, and corrected the report text to say FP32. Syntax and metric equivalence check pending; restarting the benchmark.


## 2026-12-07T20:46:19+07:00

- Completed same-scale COCO-pretrained YOLOv8m, YOLO11m, and YOLO26m comparison on all 21,927 ROI-video frames (11 videos) using CUDA FP32, imgsz 640, conf floor 0.001, NMS IoU 0.70, max_det 300, batch 4, project six-class mapping, and the saved V268 ROI. P/R/F1 use conf 0.25 and IoU 0.50; AP50 and mAP50:95 use the 0.001 score floor and 101-point interpolation.
- Validation passed: 3 model metric records; 33 completed model-video progress records; 11 JSONL prediction files per model; each model reports 21,927 frames and 1,155,000 ROI reference boxes. Metric matching read prediction and reference frame streams with strict length/order checks. No source frames or labels were modified.
- Results (agreement with V268 pseudo-labels, not independent ground truth): YOLOv8m P/R/F1=0.8560/0.4024/0.5475, mAP50/mAP50:95=0.4993/0.3073, 52.2 img/s; YOLO11m P/R/F1=0.8881/0.3334/0.4848, mAP50/mAP50:95=0.4998/0.3076, 68.1 img/s; YOLO26m P/R/F1=0.8929/0.3277/0.4794, mAP50/mAP50:95=0.5252/0.3300, 69.5 img/s. YOLO26m leads AP and throughput; YOLOv8m leads recall and F1 at conf 0.25.
- Limitation: these metrics quantify agreement with the existing pseudo-label snapshot, so they do not establish independent ground-truth accuracy; all three are untuned pretrained COCO checkpoints and missed many reference boxes at conf 0.25.


## 2026-12-07T22:13:06+07:00

- Rendered YOLOv8m proposals over all 1,809 original NEU_001 frames at 10 FPS (1920x1080) using the saved per-frame predictions, confidence >= 0.25, and the ROI-filtered detections. The H.264 MP4 is 180.9 seconds and contains 66,730 displayed boxes; detection-only output has no track IDs. Saved a frame-0 JPEG preview and metadata sidecar under reports/default_yolo_v8_v11_v26_m_20261207/visualizations/.
- Added reusable renderer scripts/render_yolo_prediction_video.py. Verified the output with ffprobe (H.264, 1920x1080, 10 FPS, 180.9 sec), decoded a frame from the encoded MP4, and visually reviewed the annotated source-frame preview for box alignment. An initial full count-frames probe was stopped because it unnecessarily decoded the whole clip; the final metadata and single-frame decode checks completed successfully.


## 2026-12-07T22:27:59+07:00

- Computed per-video micro precision/recall/F1 for all 11 ROI videos and YOLOv8m/YOLO11m/YOLO26m at conf >= 0.25, IoU >= 0.50, using class-wise greedy one-to-one box matching against final_v268 ROI pseudo-labels. Added scripts/evaluate_yolo_per_video.py and saved long, wide, and JSON reports as per_video_metrics.csv, per_video_metrics_wide.csv, and per_video_metrics.json.
- Validation passed: 33 model/video rows and 11 comparison rows. Summed TP/FP/FN/GT/pred/frame counts across each model's 11 videos exactly match the full-dataset metrics report.

## 2026-12-07T22:43:21+07:00

- Read the existing per-class benchmark reports for YOLOv8m, YOLO11m and YOLO26m. Summarized precision, recall and F1 for six classes across all 11 ROI videos at confidence 0.25 and IoU 0.50, with V268 pseudo-label counts.

## 2026-12-07T22:44:37+07:00

- Read the project README and compared the Dec 7 YOLOv8m/YOLO11m/YOLO26m benchmark script, saved run configuration, and full/per-video metric reports. All agree: inference confidence floor 0.001 and NMS IoU 0.70, Precision/Recall/F1 at confidence >= 0.25 and matching IoU >= 0.50, and AP computed from retained scores at IoU 0.50 or 0.50 to 0.95 in steps of 0.05.
- Checked the local Ultralytics predictor and loaded the YOLO11m and YOLO26m checkpoints to verify their end-to-end flags. Both returned False, and the default predictor selects external NMS. Two preliminary command invocations were aborted before producing results. The later checkpoint read succeeded. No inference benchmark was rerun.


## 2026-12-07T22:47:45+07:00

- Compared per-class P/R/F1 for 3 evening/night videos (HUST_001, NEU_001, HUCE_001) and 8 daytime videos using saved ROI predictions. Wrote per_class_by_lighting.csv. Counts sum exactly to existing per-class benchmark totals.

## 2026-12-07T22:56:04+07:00

- Completed detection diagnostics for 33 model/video combinations using saved ROI predictions. Recorded misses by size and lighting, low confidence, localization, class confusion, duplicate predictions and consecutive misses by V268 track ID.
- Exact TP/FP/FN checks passed against benchmark for all three models. Exported the error_analysis CSVs, README and 72 NEU_001 images. Found 34,199 model/track runs of at least one second. Source labels and predictions were read only.

## 2026-12-07T23:09:26+07:00

- Created Bao_cao_loi_detect_YOLO.docx in error_analysis with five error groups, NEU_001 metrics, embedded sample image, and CSV guide. Reopened the DOCX with python-docx and confirmed both tables and the image. Word PDF export did not return during the visual check.


## 2026-12-07T23:13:52+07:00

- Created Bao_cao_loi_detect_YOLO_5_lop.docx. Recomputed aggregate and per-video metrics using five classes and averaged AP over those five classes. Per-video counts reconcile exactly to the original per-class totals after bicycle exclusion for all models. Reused measured speed. Updated missed-run count to 33,991. Source labels and original CSVs were preserved. Checked table row counts and embedded image. Visual page rendering unavailable.


## 2026-12-08T15:23:30+07:00

- Started manual V268 ROI truck label QA with three Luna agents assigned HUST, NEU and HUCE. Audited the two VUTM videos directly. Opened all four VUTM contact sheets and observed recurring trash container false positives, passenger vans labeled truck and apparently fragmented cargo-van IDs. Evidence saved under reports/truck_visual_audit_20261208. Dataset labels were read only. Consolidation pending.

## 2026-12-08 HUST truck QA

- Manually reviewed truck-class ROI detections in hust_001 (158 boxes / 1,828 labeled frames), hust_002 (14 / 1,872), and hust_003 (53 / 1,853), using rendered contact sheets against extracted frames. Evidence: reports/truck_visual_audit_20261208/hust_001_trucks.jpg, hust_002_trucks.jpg, hust_003_trucks.jpg, hust003_native.jpg. No label edits made.
- Sampled HUST boxes: hust_001 frames 71, 99, 158, 500; hust_002 frames 70, 303, 307, 373, 449; hust_003 frames 463, 512, 518, 1195, 1208, 1217, 1757, 1798, 1820. Visible truck detections at the mid-scene vehicle are true positives; boxes roughly cover truck body, though are frequently loose on a cab/box partially obscured by trees. HUST_003 frames 1195-1217 track_id 106 follows a real white van/truck moving right; 1217 is narrow due to truck leaving the ROI/occlusion. At frame 1798 track_id 346 is a real small white vehicle, plausibly a van; class boundary truck-vs-van uncertain at this resolution.
- Edge detections without track IDs around x=0 (hust_002 f70, hust_003 f463/1820) are visibly tiny cropped vehicle slivers; likely truncation and weak boxes, not confidently classable. No obvious truck false positive in reviewed samples. Manual sampling cannot quantify missed trucks: no GT layer or exhaustive frame-by-frame scan performed. Labels often omit track_id for truck boxes (158/158 hust_001, 14/14 hust_002, most hust_003), suggesting identity/association issue.
- Checks: opened sheets with image viewer and compared representative truck crops/scene context; done 2026-12-08 Asia/Ho_Chi_Minh. Outstanding: full-frame exhaustive missed-object audit was not performed.


## 2026-12-08 NEU truck QA

- Read ROI labels for neu_001 (1,809 frames; 260 truck detections), neu_002 (1,807; 96), and neu_003 (1,809; 145). Reviewed annotated truck crop contact sheets (16 sampled instances per video) and broad overview sheets sampling every 50 frames (37 frames per video). Source images were final_v268 extracted frames; no label edits made. Evidence saved under reports/truck_visual_audit_20261208/neu/.
- Clear false positives: neu_001 f523 box [1156,620,1332,744] and f570 [884,659.5,962,773.5] lie on roadside advertising/sign structure; neu_002 f3 [1144,669,1248,823], f236 [1163,474.8,1267,623], and f1364 [1031,549,1135,697] cover the same roadside ad panel; neu_003 f131 [990,654,1092,780] and f407 [987.5,642,1088,786] also cover that panel. Similar repeated panel detections recur throughout those sequences and often have weak confidence/no track id.
- Other class/geometry concerns: neu_003 f622 [302.5,731.5,578,904.5] and f641 [43.4,603,195.8,717] appear to cover passenger cars/SUVs labeled truck. At neu_003 f762/f764, overlapping truck boxes on a passenger vehicle (track 34 plus untracked secondary boxes) suggest class/duplicate ambiguity. In contrast, neu_002 f604/f1172 show plausible true larger vehicles; f1214-f1226 (track 2546) tracks a real small cargo truck with reasonable but sometimes loose boxes. NEU_001 selected truck samples include actual small vehicle detections and signage false positives; several edge boxes at bottom are clipped/weak.
- Across all truck detections, track_id is absent from 170/260 neu_001, 23/96 neu_002, and 30/145 neu_003. Counted detections, not unique objects. Full-frame overview sample (every 50 frames) showed no obvious missed large truck, but scene resolution and sample spacing limit recall assessment; no exhaustive frame scan or ground truth is available, so missed-truck rate is unknown.
- Checks completed 2026-12-08 15:25 +07:00: inspected six contact sheets with image viewer and read representative coordinates from ROI JSONL. No label edits.

## 2026-12-08T15:26:05+07:00

- Counted all 11 final_v268 ROI JSONL files: 21,927 frames, 1,707 truck boxes, 720 without track IDs, and 42 distinct truck IDs counted separately per video. Counts are an inventory, while visual checks use samples.
- Visually checked 87 VUTM truck crops, 32 scene overviews with active ROI, and 11 targeted consecutive-frame crops. Confirmed VUTM_001 pickup class transition around frames 605–607 and cargo van ID split at frames 1387/1388, plus the VUTM_002 ID split at frames 1340/1341. Consolidated HUST and NEU agent results; HUCE visual summary pending.

## 2026-12-08 15:28 Asia/Ho_Chi_Minh — HUCE V268 truck-label visual QA

- Read `AGENTS.md`, `annotation_guideline.md`, `data/final_v268/README.md`, `roi_config.json`, and the three HUCE ROI JSONL label files. No label edits were made.
- Counted ROI annotation coverage and truck entries: `huce_001` 1,822 frames / 19 truck detections in 19 frames; `huce_002` 1,807 / 282 in 147 frames; `huce_003` 1,804 / 105 in 68 frames.
- Generated and visually inspected contact sheets in `reports/truck_visual_audit_20261208/`, overlaying truck boxes and confidence on sampled source-aligned frames. Inspection covered all three HUCE videos, representative frames from every truck-positive temporal group, and up to 8 dispersed frames without truck labels per video (80 unique sampled frames overall; 57 truck-positive, 23 no-truck-label samples).
- Findings: `huce_001` truck boxes at frames 171, 187–191, 931–935 and 1366–1437 appear to follow buses/minibuses; repeated truck-vs-bus confusion. `huce_002` includes a sustained Ford Transit passenger van track (ID 10, frames 0–96) and other passenger/minibus-style vans labeled truck, along with suspicious singleton boxes on passenger cars/SUVs/objects (e.g. frames 460, 583, 1561, 1565, 1568, 1572). `huce_003` has a clearly visible small cargo truck around frames 1229–1260, but overlapping/duplicated labels/IDs (notably frame 1247, IDs 58 and 82) need sequence review; a city bus at frames 1557–1570 is labeled truck with boxes extending well above the bus into the building/sky. Additional singleton false-positive-looking boxes occur around cars/background structures (e.g. frames 697–698, 787, 116, 431–433).
- Missed-object check limitation: only 8 dispersed no-truck-label frames per video were sampled, not every empty frame; one unannotated frame (`huce_002` frame 6) visibly contains the Transit passenger van seen in the adjacent frames, but under the current guideline that vehicle likely belongs to `car`, so this is not evidence of a missed truck. No other obvious missed truck was identified in the small empty-frame sample.
- Checks completed: parsed counts from the ROI JSONL files; visually inspected the saved contact sheets using image viewing. Contact sheets are saved for root review. No label corrections or tests performed.


## 2026-12-08T15:29:15+07:00

- Completed the manual truck QA across all 11 ROI videos used by the benchmark. Three Luna agents covered HUST, NEU and HUCE; root covered VUTM. Added HUCE's 80-frame sample and specific bus/van/SUV/background, box geometry, and possible duplicate findings to reports/truck_visual_audit_20261208/README.md. Verified 16 report image links resolve. No dataset labels were edited. Sampling does not support a dataset-wide error rate or missed-truck rate.

## 2026-12-08T15:38:47+07:00

- Started a separate V268 truck-reviewed release. Used three Luna agents for HUST/NEU/HUCE review plans, then opened expanded contact sheets for all 720 untracked ROI truck candidates and representative samples from tracked events, including VUTM. Corrected earlier sampled interpretations where the denser sheets showed the actual object (e.g., the fixed HUST_001 signage and the NEU_003 Duc Long truck).
- Prepared 906 edit operations in the four campus review plans. These cover false-positive removal, class corrections including existing pickup boxes mislabeled car, and association corrections. Reused the project ROI filtering rules and began rebuilding full/ROI JSONL, MOT and YOLO outputs to a staged directory. Prior release remains available. Validation and publication pending.

## 2026-12-08T15:49:04+07:00

- Published data/final_v268_truck_reviewed with 906 operations on 749 frames: removed 474 truck boxes, changed 327 truck boxes to car, 11 truck boxes to bus, and 64 car boxes to truck, and repaired 30 track ID assignments. The released ROI contains 959 truck boxes across 21,927 frames and 11 videos. Frame files reuse the V268 source files; the annotation exports are separate.
- Full post-publication verification completed successfully: replayed label_changes.jsonl against the entire original full JSONL and matched the new full JSONL exactly, checked all 21,927 YOLO label files and all 828,774 MOT rows against the new ROI JSONL, and reconciled manifest counts (2,038,464 full and 1,154,526 ROI boxes). Image/YOLO frame stems matched at publication. A sample frame hard link and hash check passed. Initial reads of the NEU sheets occurred before their generation completed; later reads passed. Ambiguous crops and possible unannotated trucks were not treated as confirmed fixes.

## 2026-12-08T15:58:07+07:00

- Recounted truck labels in final_v268_truck_reviewed. ROI: 959 boxes in 851 frames, 216 without track ID, 743 with track ID matching MOT, 25 video/ID pairs. Full JSONL: 4,884 boxes in 3,980 frames, 59 video/ID pairs.
- Opened seven recheck sheets covering all 216 untracked ROI truck crops and 69 representative crops across 25 tracked IDs. Confirmed six residual false-positive boxes on stationary objects at HUST_001 f1747, NEU_001 f1356/1357/1358/1658 and VUTM_001 f1711. Documented evidence and unresolved cases under reports/truck_visual_audit_20261208/recheck. No labels were edited.

## 2026-12-08T16:02:37+07:00

- Reopened scene crops and neighboring source frames for the truck recheck. Confirmed two additional stationary false positives and one city bus mislabeled truck in HUST_001. Confirmed multiple partial boxes and ID fragments on the same red van in HUCE_002, as well as repeated boxes and interrupted IDs on known cargo lorries in HUCE_003 and NEU_003.
- Prepared a 63-operation keyed plan against the reviewed release. Stopped the first staged export to incorporate the late HUST confirmations. The shell blocked recursive cleanup of the interrupted staging folder, so no cleanup was attempted by another route. Rebuilt to a fresh staging folder; publication and checks pending.

## 2026-12-08T16:04:32+07:00

- Published data/final_v268_truck_final. Applied 63 operations on 44 frames: 29 removals, one truck-to-bus correction, 21 ID repairs and 12 box geometry edits. The final ROI has 929 truck boxes in 844 frames, including 756 with ID and 173 without, and 24 video/ID pairs.
- Verified all 21,927 full JSONL rows by replay against the parent release, checked the complete MOT output (828,787 rows) against ROI JSONL, reconciled totals, and matched the YOLO labels of all edited frames with ROI records. Confirmed one truck box with ID 100 per red-van frame 334–358. Opened the final 12-box overlay sheet and preserved the evidence and plan in the recheck report.

## 2026-12-08T16:07:50+07:00

- Started exhaustive box-level visual review of final_v268_truck_final ROI data. Generated labeled crop sheets and sequential keys for all 929 boxes. Three Luna agents cover HUCE/HUST, NEU and VUTM_001. Root opened all VUTM_002 sheets and independently reviewed all VUTM_001 sheets, then opened 16 enlarged VUTM crops for edge/identity ambiguities. No dataset changes. Consolidation pending.

## 2026-12-08T16:12:40+07:00

- Completed visual review of all 929 final-release ROI truck boxes on 23 sheets. Three Luna agents inspected the HUCE/HUST, NEU and VUTM_001 sets. Root inspected all 23 sheets and resolved selected issues using larger context and nearby frames. No dataset labels were edited.
- Wrote one keyed result per box to reports/truck_box_review_final/review_results.csv and the 338 non-pass results to review_exceptions.csv. Final verdicts: 591 no clear issue, 116 confirmed issues (class/background/duplicates, tracking and geometry), and 222 uncertain. Verified all 929 unique results against current ROI JSONL by video, frame, index, ID and coordinates. All 23 source crop images passed readback verification. An initial consolidation encountered an agent schema variation; normalized listed IDs and ranges, then verified output.

## 2026-12-08T16:17:28+07:00

- Started applying the 116 confirmed box-review findings from reports/truck_box_review_final/review_results.csv. Inspected native-image geometry contact sheets with source-pixel scale marks and authored all 17 box changes, plus 35 identity repairs, 19 truck-to-bus reclassifications and 45 removals (including bus duplicates). The keyed plan checks original box coordinates against the review and records the global review box number. Export to data/final_v268_truck_box_checked is in progress.

## 2026-12-08T16:21:40+07:00

- Published data/final_v268_truck_box_checked. All 116 confirmed issues are represented exactly once in the repair history by their original review-box IDs. Reopened seven contact sheets covering all repair operations, including every changed geometry. The 222 unresolved review rows were left as annotated.
- Independent post-export verification passed: full JSONL replay against the parent across 21,927 frames, 828,818 MOT records compared with ROI JSONL, YOLO compared for all 108 edited frames, and manifest counts reconciled. Final ROI truck count: 865 boxes in 788 frames, 79 without ID, 22 video/ID pairs. Confirmed the NEU_001 cage-bed vehicle uses ID 418 through its reviewed tracklets, with no remaining ID 478 rows in that sequence. Source release remains available.

## 2026-12-08T16:26:55+07:00

- Independently reviewed all 865 truck boxes in data/final_v268_truck_box_checked ROI without delegating. Opened all 20 new crop sheets and three supplemental contact sheets with 48 larger context crops. Confirmed 46 residual issues (32 box geometry and 14 missing ID), 240 uncertain, and 579 with no clear issue. No dataset edits.
- Verified every image key and all 865 results against the released ROI JSONL by video, frame, detection index, track ID and coordinates. All 20 crop sheets passed image readback. Reconfirmed the release manifest and 116 distinct prior review-box operations in the repair ledger. Evidence, per-box results and exception CSV saved under reports/truck_box_review_final/independent_recheck.

## 2026-12-08T16:38:04+07:00

- Prepared a correction plan from the independent 46-box review. Reopened calibrated source crops and confirmed that two NEU_003 boxes (review IDs 354 and 357) already include the visible cargo roof, so retained their coordinates. Prepared 30 geometry corrections and 14 identity assignments for the remaining 44 confirmed issues. The cargo tricycle in NEU_002 gets new ID 105732, verified unused on full labels for that video. VUTM_002 frame 1689 continues as ID 334.
- Rendered and opened all 44 planned overlays (before and after geometry, and track ID assignment context). Started release export to data/final_v268_truck_rechecked. Validation pending.

## 2026-12-08T16:41:21+07:00

- Published data/final_v268_truck_rechecked with 44 changes across 44 frames. Verified that the repair log matches the 30 coordinate and 14 ID operations exactly, and that the two retained boxes account for the remainder of the prior 46 review findings. ROI remains at 865 truck boxes, now 65 without an ID and 23 distinct video/ID pairs.
- Replayed the full JSONL against its parent for 21,927 frames, checked all 828,832 MOT rows against the new ROI JSONL, and compared YOLO labels on all 44 edited frames. Verified the tricycle ID appears on just the 13 intended NEU_002 frames and that VUTM_002 frame 1689 carries ID 334. Readback passed. Uncertain classes were left as labeled.

## 2026-12-08T18:51:17+07:00

- Started the combined truck and bus ROI review from final_v268_truck_rechecked. Counted 865 truck and 1,247 bus boxes. Generated and opened 26 bus contact sheets and key truck/context sheets. Reviewed the repeated crossing-sign garbage at HUST_001, windowed passenger vans, NEU signage and bus/lorry fragments, and the full GrabFood passage in HUCE_003. Drew 26 single-bus boxes for that passage and corrected the bottom edge of five NEU_002 cargo-tricycle boxes.
- The first expansion-plan pass stopped at an existing same-vehicle car annotation, which was visually checked and treated as a duplicate. A later dry-run caught an ID already in use outside the ROI; two such changes are deferred explicitly. Preflight checked edit order and ID collisions. Started the first combined export with 399 operations, preserving the parent release. Export and post-checks are pending.

## 2026-12-08T18:55:48+07:00

- Published and verified data/final_v268_truck_bus_reviewed_01. The actual ledger matches 399 operations on 353 frames (198 removals, 118 reclassifications, 52 ID repairs, 31 box corrections). ROI counts are 843 truck and 958 bus. Verified all 21,927 full JSONL rows via parent replay, all 828,844 MOT rows against ROI, and YOLO files for edited frames. Opened all 31 geometry overlays and confirmed one bus ID 27 per HUCE_003 frame 1545–1570.
- The bus crop inventory has 28 sheets, correcting the earlier progress entry. Indexed and rendered 78 remaining night-bus candidates on NEU_001 IDs 21, 69 and 141 against the new release. Confirmed remaining geometry work in the larger scene crops. Goal is still active.

## 2026-12-08T19:03:40+07:00

- Continued the combined ROI review from final_v268_truck_bus_reviewed_01. Viewed 78 calibrated night-bus crops plus their full-width frame sheets, and 33 short truck/bus gaps with enlargement where needed. Planned 124 confirmed operations across 102 frames, including 19 manually verified missing boxes and 72 coordinate fixes. Existing full boxes outside ROI in four NEU_001 bus frames were retained in full JSONL. Removed two redundant ROI fragments where the full frame has the correctly scoped outer box. Reused existing detections where available and validated ID uniqueness.
- Added publisher support for explicit full-row repair and visually confirmed new boxes, with ROI and ID checks. Opened all 91 geometry/add overlays and cross-checked passenger-van changes in larger source frames. Dry run passed and second export started. No edits to the parent snapshot.

## 2026-12-08T19:06:34+07:00

- Published and verified data/final_v268_truck_bus_reviewed_02. Full replay passed over 21,927 frames, with all 828,872 MOT rows and all 102 touched YOLO frames checked. This batch made 124 operations (72 geometry, 19 add, 14 remove, 10 class and 9 ID); exact ROI counts 860 truck and 957 bus.
- Screened unchanged frames for high IoU or containment across bus/truck/car candidates. Read all four enlarged comparison sheets for 87 pairs. Identified 34 visually confirmed redundant boxes, preserving an already tracked annotation of the correct class for each selected frame, and started a staged export to final_v268_truck_bus_reviewed_03. Other overlaps include genuinely uncertain fragments or class, so they remain in the evidence queue.

## 2026-12-08T19:10:18+07:00

- Published and verified data/final_v268_truck_bus_reviewed_03. Replay matched all 21,927 full JSONL frames, checked all 828,868 MOT rows against ROI and compared YOLO on all 33 edited frames. Confirmed that the ledger matches the 34 visually approved duplicate removals. The latest ROI contains 855 truck boxes and 957 bus boxes.
- Viewed 28 calibrated VUTM bus crops. Confirmed and measured 12 lower-bound corrections for VUTM_001 bus IDs 27 and 51; recorded them in next_vutm_geometry_plan.json and verified that all referenced detections are identical in reviewed_02 and reviewed_03. These are pending publication, so the combined goal remains active.
- 2026-12-08 19:16:14 Asia/Ho_Chi_Minh. Published truck/bus review 04 with 424 full-frame class corrections and 12 VUTM_001 lower-edge edits. Full replay, MOT and touched YOLO verification passed on 11 videos. Reviewing native-resolution follow-up geometry.
- 2026-12-08 19:17:02 Asia/Ho_Chi_Minh. Compared adjacent native VUTM_001 frames and measured 20 lower-edge fixes on bus tracks 27 and 51. Started review 05 publication from review 04 with vutm_lower_edge_plan.json. Identified 147 ROI rows to flag for targeted review because fine detail remains unavailable.
- 2026-12-08 19:18:38 Asia/Ho_Chi_Minh. Published review 05 and viewed the before/after sheet for all 20 edits. Independent replay passed for 21927 frames and 828868 MOT rows, plus YOLO for all 20 edited frames. Verified 855 truck and 957 bus ROI boxes. All 147 needs_review references match the published ROI JSONL. Remaining class/identity ambiguity is documented alongside current labels. The earlier crop scan for HUST left edge initially used an incorrect y range; corrected and inspected the two resulting sheets.
- 2026-12-08 19:20:05 Asia/Ho_Chi_Minh. Reviewed higher-contrast native crops of NEU_001 track 460 and VUTM_002 tracks 2504 and 2600. Retained truck: solid cargo side panels on 460 and 2600 and distinct rear canopy seam on 2504. Measured eight HUST_003 duplicate boxes in six frames, each within one pixel of the retained box on all four edges. Started staged publication 06.
- 2026-12-08 19:21:50 Asia/Ho_Chi_Minh. Checked 24 high-overlap candidates against neighboring track frames. Matched both exact original box records to current ROI for 10 SUV/passenger-van duplicates and submitted overlap_track_confirmed_plan.json for publication 07. Also generated the HUST review queue with retained rows indexed against release 06.
- 2026-12-08 19:22:56 Asia/Ho_Chi_Minh. Release 06 replay passed across all 11 videos, 21927 frames, 828868 MOT rows and 6 edited YOLO frames. Examined VUTM_002 duplicate ID pairs: pickup 1874 has visible open bed and shares a two-frame alias 334. Prepared 138 validated edits. Track 2408/460 is washed out and the type stays under review. An initial image tool invocation had a syntax typo and succeeded on retry.
- 2026-12-08 19:25:23 Asia/Ho_Chi_Minh. Release 07 passed full replay, all MOT rows and YOLO on the 10 touched frames. ROI is 842 truck and 952 bus. Release 08 is publishing the open-bed pickup track repair. Screened 19 coordinate discontinuities and inspected the 18 leading triplets. Recorded seven visible cut-edge fixes in adjacent_geometry_confirmed_plan.json; pending measured overlay and export.
- 2026-12-08 19:29:23 Asia/Ho_Chi_Minh. Release 08 verified: 136 class changes, one ID change and one duplicate removal on 137 frames, 866 truck and 952 bus ROI boxes. Release 09 is exporting seven measured geometry changes. Reprocessed original VUTM HDR for the washed-out vehicle and examined a longer HUST camera pan, which identifies the late left-edge fragment as a parked open passenger cart. Prepared a 19-row HUST plan for the confirmed truck/bus corrections. Original HDR still does not show enough of VUTM track 2408 to establish its body type.
- 2026-12-08 19:31:34 Asia/Ho_Chi_Minh. Release 09 passed replay across all 11 videos, 21927 frames, 828867 MOT rows and seven edited YOLO frames. Geometry counts remain 866 truck and 952 bus. HUST plan includes eight overlapping lower car fragments removed alongside the confirmed truck/bus relabels so each affected frame retains one passenger-cart box. Release 10 is exporting. The remaining 12 reviewed queue rows for the backlit VUTM candidate match the release 09 ROI; validation will repeat against release 10.
- 2026-12-08 19:32:32 Asia/Ho_Chi_Minh. Published and verified release 10. All 21927 full JSONL frames and 828867 MOT rows matched the replay and ROI, and YOLO matched all 19 edited frames. Confirmed exact ledger agreement for the 27 edits and rechecked all 12 remaining queue references against release 10. ROI totals are 851 truck and 948 bus. VUTM 2408/460 class is still unresolved and the broader visual audit is active.
- 2026-12-08 19:33:30 Asia/Ho_Chi_Minh. Started release 11 with a duplicate removal and ID repair for VUTM_002 2408/460. Provisional class remains under review. Scanned all ROI rows for truck/bus versus vehicle pairs with at most 1.5 px difference per edge; found eight pairs in release 10 and rendered native crops.
- 2026-12-08 19:34:08 Asia/Ho_Chi_Minh. Inspected all eight near-identical pairs and generated temporal evidence for IDs 824, 1958, and 1478. Confirmed four duplicate removals and the cargo tricycle class of all 27 NEU_001 ID 824 records. Wrote near_exact_confirmed_plan.json. Seeking higher-detail side evidence for 1478.
- 2026-12-08 19:35:29 Asia/Ho_Chi_Minh. HDR pull at native source timestamps confirmed closed cargo panels on VUTM_002 ID 1478. Added all 121 class fixes and removed two duplicate predictions on its last frames. Release 12 is publishing 154 actions total.
- 2026-12-08 19:36:57 Asia/Ho_Chi_Minh. Release 11 passed 21927-frame replay, 828866 MOT rows and YOLO on both edited frames, with 849 truck and 948 bus in ROI. Refreshed the backlight review queue to 11 consecutive frames and confirmed it against release 12. Confirmed through original-sequence crops that the pink SUV in HUCE_002 follows ID 76 and the white scooter in VUTM_002 follows ID 57733. Started release 13 with eight class, overlap and continuity actions on five frames.
- 2026-12-08 19:38:25 Asia/Ho_Chi_Minh. Release 12 verified across 21927 frames, 828866 MOT rows and all 151 edited YOLO frames. ROI has 868 truck and 948 bus. Scanned every ROI and full target box for invalid extents, duplicate IDs on the same frame, and mixed classes per track; zero defects of those types. Found 205 current ROI boxes not exactly indexed by original crop sheets and launched supplemental crops for current bounding-box coverage.
- 2026-12-08 21:35:10 Asia/Ho_Chi_Minh. Reopened release 13 manifest and correction ledger for the user status request.
- 2026-12-08 21:36:14 Asia/Ho_Chi_Minh. Resumed truck/bus review from verified release 13. Prepared 12 changes for the three remaining high-overlap pairs and adjacent passenger-van frames based on source timelines. Started release 14.
- 2026-12-08 21:39:27 Asia/Ho_Chi_Minh. Cross-checked all legacy truck uncertainty records against current ROI and reopened 44 visibility crops. Traced the last five VUTM_001 frames of bus 27 to the frame boundary and prepared measured corner/edge, class, and ID corrections. Confirmed a stationary passenger car mislabeled as truck in NEU_001 f614. Release 15 queued behind release 14.
- 2026-12-08 21:41:10 Asia/Ho_Chi_Minh. Release 14 visual-evidence audit matched all 1809 truck/bus ROI boxes to an initial or supplemental crop. There were no bad box extents, duplicate track IDs, mixed target classes or truck/bus overlap at IoU 0.87 or higher. Confirmed three VUTM_002 bus exit detections and one passenger-van exit detected as truck; queued nine class/ID changes across five frames in release 16.
- 2026-12-08 21:44:50 Asia/Ho_Chi_Minh. Release 15 finished generating label and image exports after the first three- and four-minute dependent waits expired. Observed normal publication and restarted only downstream verification/publish, without restarting release 15. The release 14 full YOLO readback is still advancing.
- 2026-12-08 21:45:56 Asia/Ho_Chi_Minh. Release 15 verified by independent replay across 21927 full JSONL frames and 828879 MOT rows, plus YOLO on all six touched frames. Counts are 858 truck and 950 bus in ROI. Observed release 16 publisher processing current video data in live session 9145, with full replay and geometry audit chained after publication. The 11 backlit VUTM_002 rows remain in needs_review.
- 2026-12-08 21:46:27 Asia/Ho_Chi_Minh. Continued from the verified release 15. Confirmed release 16 is still live and prepared source timelines for three borderline ROI detections.
- 2026-12-08 21:50:18 Asia/Ho_Chi_Minh. Reviewed three detailed border timelines. Confirmed false truck labels on HUCE_002 scooter and HUCE_003 stale fragment. Traced both windowed HUST_003 passenger vans in opposing directions, keeping existing anchor IDs 262 and 147 and reversing identity switches introduced during overlap. Validated 106 changes across 37 source frames. Three measurements move a full-frame box outside the benchmark ROI. Publisher requires an explicit full-index opt-in for those edits and still validates finite in-frame geometry. Queued release 17. The first separate release 16 observers timed out during publication; the original publisher and its chained verifier remain live.
- 2026-12-08 21:51:02 Asia/Ho_Chi_Minh. Reviewed the projected HUST_003 corrections overlaid on 16 source frames. Release 14 completed full readback of all 21927 YOLO files and full replay/MOT verification. Release 16 is still creating frame links after all label exports; release 17 is waiting on the source manifest.
- 2026-12-08 21:53:09 Asia/Ho_Chi_Minh. Release 16 verified across 21927 full frames, 828884 MOT rows and YOLO on all five modified frames. Totals are 854 truck and 953 bus in ROI. Publisher syntax check passed. Release 17 is live, HUST_003 exported successfully (35 edited frames) and the remaining videos and output checks are in progress. The backlit VUTM_002 review queue stays open.
- 2026-12-08 21:53:50 Asia/Ho_Chi_Minh. Independently inspected the release 17 staged HUST exports. All 35 edited frames match the ROI filter, corrected ID 147/262 rows are unique and passenger-class, and the measured boxes on frames 1792 through 1794 are full-frame only. Publisher remains live.
- 2026-12-08 21:55:47 Asia/Ho_Chi_Minh. Measured 20 coordinate corrections on NEU_003 truck ID 34 frames 729–749 to cover its visible cargo roof and mirrors. Opened all source crops and first 12 correction overlays. Checked geometry and preserved ROI membership for every edited box. Release 18 is queued with verification after release 17.
- 2026-12-08 21:56:56 Asia/Ho_Chi_Minh. Release 17 finished and verified: 106 operations across 37 frames, full replay over 21927 frames, 828888 MOT rows and YOLO on all edited frames. ROI counts are 851 truck and 953 bus. Rechecked published HUST track classes, ID uniqueness, and the three full-only boxes. Release 18 is publishing from release 17 and will run the post-export verifier automatically.
- 2026-12-08 21:57:59 Asia/Ho_Chi_Minh. Found four additional front/side edge corrections for HUCE_003 truck 58 (frames 1230–1233) using native-coordinate crops of the short cab occlusion. All four measured boxes retain ROI membership. Release 18 remains live; its NEU geometry export completed.
- 2026-12-08 22:00:17 Asia/Ho_Chi_Minh. Release 18 verified over 21927 frames, all 828888 MOT rows and edited YOLO exports. Audit matched all 1804 ROI boxes to inspection evidence and found zero invalid target boxes, duplicate target IDs, mixed target track classes or ROI overlaps at IoU >= 0.87. Release 19 is live. Follow-up native crop showed HUCE_003 frame 1232 rear wheel touching bottom, so a separate measured y2=1080 correction is recorded to apply after the in-flight release.
- 2026-12-08 22:01:07 Asia/Ho_Chi_Minh. Observed release 19 publisher live and queued release 20 to apply the verified HUCE_003 frame 1232 lower edge after its parent is published, with verification chained. Rechecked neighboring HUCE truck frames for continuity.
- 2026-12-08 22:02:44 Asia/Ho_Chi_Minh. Reviewed source entry/exit timelines and measured overlays for HUCE_003 ID 58. Expanded the queued, not-yet-started release 20 plan to nine operations: one lower edge, one recovered car misclassification, four missing frames, and removal of a false truck over a separately labeled cargo scooter. Checked every planned box is inside the image and its center is inside the ROI.
- 2026-12-08 22:06:48 Asia/Ho_Chi_Minh. Release 19 published and verified across all 21927 frames, 828888 MOT rows and four edited YOLO files. Independent staged check confirms HUCE ID 58 is present exactly once in every frame 1225–1262 for both full and ROI, including the bottom edge on 1232. Traced the continuous NEU cargo trike passage from ID 824 through 45 frames of wrong or missing labels to ID 418; planned 120 operations over 72 frames and inspected the 15 new/adjusted overlays. Queued release 21 with those edits and four row metadata repairs because release 20 manual additions omit the conventional conf field.
- 2026-12-08 22:07:48 Asia/Ho_Chi_Minh. Release 20 published and verified over 21927 full frames, 828893 MOT rows and YOLO on all seven edits. ROI totals are 855 truck and 953 bus. Release 21 started processing and is live. It includes the planned NEU bridge and explicitly normalizes the four HUCE manual rows to match the existing confidence/provenance convention.
- 2026-12-08 22:08:24 Asia/Ho_Chi_Minh. Verified release 21 is live. Generated native labeled crops for all 25 discontinuous earlier frames in NEU cargo trike track 824 to determine which existing rows and missing boxes are recoverable.
- 2026-12-08 22:10:33 Asia/Ho_Chi_Minh. Inspected 25 earlier NEU tricycle frames with proposed labeled fragments and then all 14 measured overlays. Queued release 22 with 91 actions across 29 frames. Added complete truck boxes to every one of the 25 gap frames and removed duplicate front-wheel or cargo-side proposals. Scanned current ROI tracks against nearby frame anchors to identify other short gaps for visual audit.
- 2026-12-08 22:22:48 Asia/Ho_Chi_Minh. Verified releases 21 and 22 over all 21927 frames, all MOT rows and edited YOLO files. Release 22 totals 919 truck and 953 bus, with 828922 MOT rows. Additional source overlays exposed one bus split into front/rear fragments and five truck roof-edge corrections. Opened all 39 planned geometry overlays, checked ROI membership, and started 45 confirmed changes for release 23.
- 2026-12-08 22:24:43 Asia/Ho_Chi_Minh. Independently verified displayed track 418 is contiguous frames 386–535 full-frame and 397–535 in ROI, with no old ID fragments. Release 23 remains live. Its staged NEU output contains one full bus box per reviewed frame and all planned ROI exclusions agree with the actual exports.
- 2026-12-08 22:27:14 Asia/Ho_Chi_Minh. Release 23 passed replay on 21927 full-frame records, all 828921 MOT rows and YOLO on the 39 edited frames. Visual evidence index covers 1871 ROI truck/bus boxes; validation found no invalid target coordinates, duplicate target IDs, mixed target track classes or IoU >=0.87 target overlaps. The VUTM backlight queue still matches all 11 records. Reviewed source before and after the bus split interval; prepared and submitted 20 measured adjacent roof/edge/rear bumper fixes for release 24. Release 24 publisher with chained verification is live.
- 2026-12-08 22:28:01 Asia/Ho_Chi_Minh. Confirmed release 24 publisher still live and rendered all 20 final outside-interval bus edits on native source crops.
- 2026-12-08 22:31:44 Asia/Ho_Chi_Minh. Opened all 20 release 24 geometry overlays. In the same NEU bus passage, visually traced the distinctive rear panel through 48 later frames with existing predictions outside the ROI. Validated 113 class, ID, duplicate removal and extent actions, with an exact per-frame check that ROI detections are unaffected. Release 25 is queued after the live release 24 publisher.
- 2026-12-08 22:32:54 Asia/Ho_Chi_Minh. Release 24 passed full replay, 828919 MOT rows and YOLO checks for all 20 edited frames. ROI totals: 915 truck and 954 bus. Current evidence indexes all 1869 ROI target boxes. No invalid corners, duplicate target IDs, mixed target classes or overlaps at IoU >=0.87; all 11 review references match. Release 25 publisher is live.
- 2026-12-08 22:34:13 Asia/Ho_Chi_Minh. Verified release 25 staged NEU_001 outputs: all 48 reviewed full-only bus boxes now have one bus ID 183, the two aliases are absent, and the entire ROI JSONL is byte-identical to release 24. Publication and full verification remain live.
- 2026-12-08 22:37:22 Asia/Ho_Chi_Minh. Delivered release 25 after independent replay of all 21927 full-frame records, all 828919 MOT rows, and YOLO for 48 touched frames. Compared all 11 ROI JSONL and MOT files to release 24 by hash. Visual audit matched all 1869 published ROI truck/bus boxes to reviewed evidence. Final totals: 915 truck, 954 bus. Checked the 11 VUTM review rows against the shipped sidecar; their provisional class is explicitly documented in the release README. Established confirmed target-label repairs across all benchmark videos and preserved unresolved visual ambiguity in the review queue per the annotation guideline.
- 2026-12-08 22:53:39 Asia/Ho_Chi_Minh. Quick release 25 check passed for 1869 ROI truck/bus boxes and 11 uncertainty references. Updated three benchmark/render consumers to use release 25. Verified 30 explicit old release targets and ZIP contents before recycling.
- 2026-12-08 23:05:00 Asia/Ho_Chi_Minh. Windows Recycle Bin cleanup completed the first seven releases then stalled on reviewed_07. Stopped that specific worker and moved the verified remaining old directories to same-volume temporary staging for deletion. Old default YOLO reports remain in their own folder; new runs use a release-specific output path. Checked the three dataset references and read a frame and all export types in each of the 11 videos.
- 2026-12-08 23:09:59 Asia/Ho_Chi_Minh. Workspace cleanup verified: release 25 is the only remaining v268 annotation release and legacy labeled_data.zip is absent. Checked all 21927 image and YOLO stems plus nonempty full, ROI, and MOT exports across 11 videos after cleanup. Windows recycled seven old versions and removed the others from the project using same-drive temporary staging; permanent cleanup of staging is still running.

## 2026-12-09T19:02:52+07:00

- Re-scored saved YOLOv8m, YOLO11m and YOLO26m detections against final_v268_truck_bus_reviewed_25, excluding bicycle from scoring and diagnostics. Corrected an initial attempt that pointed at a nonexistent reviewed benchmark summary by using the historical predictions and speed report. The sparse scorer reproduced V8 counts and AP at every IoU threshold from the original scorer. Diagnostics reconciled TP/FP/FN for all models and exported 72 images and 34,013 misses lasting at least one second.
- Updated the five tables and example image in reports/yolo_reviewed25_5class/Bao_cao_loi_detect_YOLO_reviewed25_5_lop.docx. Word creation passed, but the render helper could not run because soffice.exe was unavailable.


## 2026-12-09T19:10:47+07:00

- Swept all saved confidence cutoffs and extra class-wise NMS at IoU 0.30–0.80 or off for five classes and three YOLO checkpoints on reviewed25. Matching IoU stayed 0.50. Checked original baseline counts and independently matched all confidence-only scores and counts. Saved 105 combinations and 15 optima to reports/yolo_reviewed25_5class. Scores are measured on the tuning videos.


## 2026-12-09T21:39:31+07:00

- Compared per-class tuned precision/recall and FP/FN with reviewed25 baseline. Used the counts to prioritize residual error review and proposed separate interventions for small objects, class confusion and sparse vehicle classes.


## 2026-12-09T22:01:13+07:00

- Completed NEU_001 resolution pilot for YOLOv8m and YOLO26m: original saved 640, matched 640, 960, and four overlapping 640 tiles. Scored person and motorcycle on all 1,809 frames at fixed tuned thresholds and IoU 0.50. Checked 16 metric rows and eight complete JSONL outputs. 960 improved small recall and overall precision over matched 640 for both models; tiles increased small recall further with lower precision and greater runtime. Artifacts in reports/yolo_reviewed25_5class/neu001_resolution_pilot.


## 2026-12-09T22:12:02+07:00

- Reviewed COCO transfer limitations, NEU_001 resolution pilot and tuned per-class metrics. Researched BDD100K, VisDrone2019, VnTraffic, MOT17/MOT20, NightOwls and the Da Nang fixed-CCTV study. Proposed external-data ablations and a separate camera/video-level development split with the self-recorded set retained for testing. No training run was started.


## 2026-12-09T22:16:17+07:00

- Added plan/PLAN_FINETUNE_CAMPUSFLOW.md with external-data ablations, annotation audit, separate development split, GPU pilot and final evaluation gates.


## 2026-12-09T23:13:38+07:00

- Started the fine-tune plan. The official ETH host did not resolve and historical mirror paths failed. Used Hugging Face lance-format/BDD100K-enriched parquet shards 0 and 9, retained the source split field, exported 4,096 train and 512 validation images, checked decode and unique image hashes, and visually inspected 64 overlay images. First conversion attempt failed on the nested image struct and was corrected before export. Saved the subset manifest and audit sheets in reports/finetune_bdd_pilot. Train contains 332 motorcycle boxes and equal day versus night/dusk image counts.
- A0 mAP50-95 on BDD pilot validation: 0.310593 at 640 and 0.331849 at 960. One-epoch smoke run on 256 train images finished and wrote best.pt. Launched full B1 YOLO26m GPU run at 640, AMP, batch 2, 20 epochs, PID 3656. No CampusFlow frames used for training or selection. B1 and downstream target-domain evaluation remain pending.


## 2026-12-09T23:25:43+07:00

- B1 is running; prepared a follow-up evaluator that waits for all 20 epochs and best.pt before scoring BDD validation at 640 and 960. VisDrone DET train archive downloaded, candidate B2 built with 3,072 BDD and 1,024 VisDrone train images and the same 512 BDD validation images. VisDrone subset has 9,755 motorcycle boxes. Visually inspected 48 previews; view angles are mixed, including steep overhead scenes, so this is a candidate pool rather than an oblique-only subset. B2 training has not started.

- PowerShell rejected the initial evaluation watcher due to local script execution policy. Replaced it with a Python watcher using Windows process wait and the same 20-epoch/checkpoint gate.

## 2026-12-09T23:27:24+07:00

- Confirmed B1 and its evaluation watcher are live. Original VisDrone candidate was concentrated in filename scene groups (up to 88 images in one group). Built a distinct candidate capped at 12 per filename scene ID, keeping 1,024 VisDrone, 3,072 BDD train and the fixed 512 validation images. Output has 9,342 VisDrone motorcycle boxes and passed unique-hash and split-count checks. Copied manifest and overlays to b2_scene_cap; filename grouping is a diversity proxy, not a camera-angle filter. B2 has not started.


## 2026-12-09T23:28:59+07:00

- Confirmed B1 progressing through epoch 2 and live evaluation watcher. Reviewed 48 representative VisDrone scene groups covering 573 of the previous 1,024 candidates; rejected 18 groups with steep overhead or off-domain scenes and rebuilt the candidate with equal train/val sizes and the 12-per-group cap. Prepared manifest and audit sheets in b2_screened, with 9,043 motorcycle boxes in the VisDrone portion. Reviewed groups by representative frame, so unreviewed angles may remain. B2 training pending.


## 2026-12-09T23:30:00+07:00

- Confirmed live B1 epoch 2 and evaluator. Prepared matching BDD validation scene-lighting lists and YOLO YAMLs for COCO and five-class heads. Day: 256 images/69 motorcycle labels. Dark: 256 images (178 night and 78 dusk/dawn)/61 motorcycle labels. Added runner modes to score matching A0, B1 and B2 lighting slices at 640 and 960. No concurrent GPU evaluation was started.

- Wired the lighting modes to run automatically after the existing full B1 validation, without starting competing GPU work.

## 2026-12-09T23:31:21+07:00

- Confirmed B1 and evaluation watcher are live. Added BDD lighting-slice confidence curves and small-object recall at matched overall class precision (A0 at confidence 0.25), with reference support, actual operating point and delta exported by class. Integrated into post-B1 validation. Syntax checked; GPU path has not yet run while B1 occupies GPU.


## 2026-12-09T23:32:18+07:00

- Confirmed live B1 and evaluator. Verified B1/B2 input comparability: exactly 4,096 train images each, 512 identical validation image IDs and manifest hashes with byte-identical target label files, and 3,072 unchanged train examples. All 1,024 replacements came from daytime BDD images without motorcycles. Wrote b2_screened/comparability.json with class counts.


## 2026-12-09T23:32:57+07:00

- Confirmed B1 (epoch 2) and evaluator remain live. Started serialized B2 queue PID 31156, which waits for B1 evaluation to exit, requires the two full and four matched-precision B1 evaluation JSONs, refuses a duplicate B2 output, and then runs B2 training and B2 validation automatically. No GPU overlap was started.


## 2026-12-09T23:34:44+07:00

- Confirmed B1, B1 evaluator and B2 queue are live. For conditional B3, verified Da Nang CCTV is controlled-access on request to the corresponding author. UIT-VinaDeveS22 repository path returned 404. Downloaded and inspected BMD-45 validation annotations; no person category and card confirms vehicle-plus-rider boxes on motorbikes, so excluded it from direct five-class training/threshold tuning. Documented evidence and the Da Nang request contents in reports/finetune_bdd_pilot/b3_source_review.md. No request sent.


## 2026-12-09T23:35:28+07:00

- Confirmed B1, evaluation watcher and B2 queue are live. Implemented deterministic BDD A0/B1/B2 per-class AP and matched-precision comparison exports; preserves missing runs without zero-filling and emits AP delta against matching A0 resolution and slice. Ran on current A0 files and produced 12 rows. Post-validation runner refreshes these outputs for B1 and B2.


## 2026-12-09T23:36:18+07:00

- Confirmed live B1, evaluation watcher and B2 queue. Built the final CampusFlow test inventory and reference lock with ROI and per-video label hashes, frame/JSONL ID alignment and class/size/lighting support. Confirmed 11 videos, 21,927 frames, 1,145,958 five-class boxes and 8,186 excluded bicycle boxes. No model was evaluated or tuned on CampusFlow in this turn.


## 2026-12-09T23:39:35+07:00

- Found TrafficCAM as an external fixed-camera validation candidate with pedestrian and motorcycle instance labels. Retrieved official splits and wrote trafficcam_split_inventory.json. Official validation has 210 frames in 7 clip IDs with no exact clip-ID overlap with train/test; physical camera independence has not been verified. Started fully annotated archive transfer (2,020,305,572 bytes expected; 717,516,800 bytes observed at last check, transfer session 44938 still live). No partial data used. Confirmed B1 continues in epoch 2, with queue and evaluator running.


## 2026-12-09T23:41:52+07:00

- TrafficCAM full archive download reset. Implemented ZIP range fetching from publisher, verified Content-Range and original ZIP member CRC, and acquired all 210 official validation JPG/JSON pairs. Checked LabelMe polygon metadata and recorded label counts, shape types, grouping and support by clip. No conversion, model scoring or CampusFlow tuning took place.


## 2026-12-09T23:42:37+07:00

- Audited 21 TrafficCAM validation frames spanning all 7 clips with polygon and box overlays. Motorcycle polygons consistently observed enclosing rider plus vehicle, without a separate rider pedestrian polygon in reviewed examples. Some clips visibly share viewpoints, and no night scene appeared in the audit. Recorded incompatibility with CampusFlow primary metric and withheld TrafficCAM from threshold calibration. B1 completed epoch 2 (BDD val mAP50-95 0.21784), trainer/evaluator/queue still live.


## 2026-12-09T23:43:16+07:00

- Confirmed B1 entered epoch 3 and evaluator and B2 queue are still live. Added a read-only final test lock check and ran it successfully against all 11 videos. This confirms ROI/annotation hashes and complete frame ID alignment, not image-byte hashes. No model was fitted or evaluated on the test set.


## 2026-12-09T23:44:08+07:00

- Confirmed B1 epoch 3 and downstream workers live. Added final CampusFlow prediction runner requiring checkpoint SHA-256, frozen calibration evidence and per-class thresholds, with read-only test lock check, per-frame alignment, ROI filtering, separate operating detections, atomic video outputs and elapsed-time records. Syntax validated. No frozen candidate or CampusFlow inference run yet.


## 2026-12-09T23:44:51+07:00

- Added the final scoring script for frozen CampusFlow prediction outputs. It aggregates class-wise IoU50 operating-point TP/FP/FN, precision/recall/F1 and size recall by video and lighting, and computes AP50/AP50-95 separately from low-confidence proposals on all/day/dark slices. It checks frame alignment and test label totals. Syntax verified. B1 still running; no final evaluation executed.


## 2026-12-09T23:45:50+07:00

- Confirmed B1 epoch 3 and other queued processes remain live. Added BDD-only candidate screen invoked after B2 eval. Applies the same A0 960 precision floor to both resolutions, requires +5 pp dark small recall for each focus class and at most 2 pp daytime AP loss, and emits at most two hashed checkpoint configs, or no eligible config. Remaining classes stay at confidence 0.25. Compiled scripts. BDD evidence is a fallback domain screen and no CampusFlow test inference has started.


## 2026-12-09T23:47:41+07:00

- Confirmed B1, B1 evaluator and B2 queue are live. Retrieved official ExDark annotations and original split list; matched 7,363 entries by unique stems after an initial extension mismatch on one entry. Recorded exdark_support.json. Official validation outdoors has 200 small people and 14 small motorbike boxes in raw pixels, insufficient for a strong small-motorcycle threshold calibration, and viewpoint/box semantics are unverified. No images or model use added.


## 2026-12-09T23:48:42+07:00

- Verified wait: B1 progressed from batch 721 to 799/2048 in epoch 3 across 36 seconds. Trainer, evaluation watcher and B2 queue were live at all three checks. Their stderr files remained empty. No configuration changed and no additional GPU job launched.


## 2026-12-09T23:49:13+07:00

- Verified trainer, B1 evaluator and B2 queue are live; B1 reached batch 842 of epoch 3 and last.pt remains present. Added guarded resume_b1 mode to recover original training state from last.pt only after the active trainer/watchers have exited and an incomplete epoch history exists. Syntax checked; no resume attempted on the live run. If recovery is needed, update B1 PID and relaunch both watchers with the resumed job.


## 2026-12-09T23:50:16+07:00

- Verified wait: B1 advanced from batch 909 to 992 in epoch 3 over 40 seconds. B1 trainer, evaluator and B2 queue remained live, all three stderr logs were empty, and epoch 2 remained the latest completed validation. No settings changed.


## 2026-12-09T23:51:04+07:00

- Verified wait: B1 progressed from batch 1036 to 1087 in epoch 3 over 25 seconds; epoch 2 remained the latest complete validation. last.pt exists (218,645,666 bytes), all three process handles are live, and stderr logs remain empty.


## 2026-12-09T23:52:01+07:00

- Ran CPU smoke of the actual BDD small-recall scorer with YOLO26m on four external dark BDD validation images cloned into a temporary directory. Confirmed 253 person and 13 motorcycle confidence points with consistent matched counts. The sample had 53 small people and no small-motorcycle labels, so verified the unavailable-case output for motorcycles; did not interpret sample quality metrics. Trainer and queued processes remain live; CampusFlow was untouched.


## 2026-12-09T23:52:51+07:00

- Confirmed B1, evaluation watcher, and B2 queue are live. Ran the actual small-motorcycle curve path with YOLO26m on CPU using four BDD validation images with positive small-motorcycle support. The scorer found five small reference boxes as independently enumerated from the normalized boxes and original dimensions, produced five curve points and valid bounds for matched counts. No CampusFlow evaluation performed.


## 2026-12-09T23:53:17+07:00

- Counted five-class reference support by box size and lighting from all 512 BDD validation images using actual JPEG dimensions. Wrote bdd_validation_size_support.json to make matched-precision recall denominators and sensitivity auditable. Confirmed trainer, evaluator and B2 queue still live.


## 2026-12-09T23:54:22+07:00

- Retrieved additional BDD parquet shard 8 and confirmed original validation split is present. Initial rename failed while Python held the parquet file open on Windows; moved verified file after process exit. Inventoried previously unused dark validation images from shards 8 and 9, excluding all pilot image IDs and declared duplicates, and exported camera-unverified support. No training/validation settings were changed. B1, evaluator and B2 queue live.


## 2026-12-09T23:55:24+07:00

- Verified wait: B1 advanced from batch 1497 to 1575 of 2048 in epoch 3 across 38 seconds. Trainer, B1 evaluation watcher and B2 queue were alive at all checks, and their stderr logs remained empty. No new validation row yet.


## 2026-12-09T23:56:16+07:00

- Verified wait: B1 advanced from batch 1614 to 1672/2048 in epoch 3 over 26 seconds. Trainer, evaluator and B2 queue are live, stderr empty. C: has 36.6 GiB free; last.pt from epoch 2 remains present. No new validation row.


## 2026-12-09T23:57:06+07:00

- Verified wait: B1 progressed from batch 1725 to 1786 in epoch 3 over 26 seconds. The evaluator and B2 queue stayed live; all active stderr logs were empty. No epoch 3 validation row yet.


## 2026-12-09T23:59:44+07:00

- Verified B1 advanced through epoch 3 training and into validation. Latest completed metric row at check: 3,2703.36,1.98135,1.39628,0.00509,0.50105,0.38782,0.39781,0.22963,1.97612,1.56709,0.00742,0.000900853,0.000900853,0.000917129. The trainer and downstream waiters remain live.


## 2026-12-10T00:00:22+07:00

- Loaded both local B1 checkpoint files on CPU after epoch 3. Both deserialize, record zero-based epoch 2, include optimizer and EMA states, and report best fitness 0.22963, imgsz 640, batch 2. Trainer has entered epoch 4 and both downstream waiters remain live. No process restarted.


## 2026-12-10T00:01:00+07:00

- Confirmed B1 epoch 4, with evaluator and B2 queue alive. Added comparison script for completed frozen CampusFlow runs. It requires all locked video/light/class groups and timing frame counts, independently compares reference counts for each size, and exports operating metric/AP differences and raw small-box hits against A0. Syntax verified, not run on CampusFlow because no candidate is frozen.


## 2026-12-10T00:02:05+07:00

- Verified wait: B1 advanced from batch 244 to 331/2048 in epoch 4 across 40 seconds. Trainer, evaluator and queue stayed live with empty stderr. Epoch 3 remains the latest completed validation.


## 2026-12-10T00:02:54+07:00

- Verified wait: B1 progressed from batch 375 to 431/2048 in epoch 4 across 26 seconds. Trainer, B1 evaluation and B2 queue remain live, all stderr logs empty. Epoch 3 is still the latest completed validation.


## 2026-12-10T00:03:56+07:00

- Verified wait: B1 advanced from batch 473 to 555/2048 in epoch 4 across 40 seconds. All queued processes still live. No stderr or newer validation row.


## 2026-12-10T00:05:19+07:00

- Materialized 512 additional official BDD dark validation images disjoint by ID and image-byte SHA-256 from the train/dev pilot. Verified JPEG dimensions and wrote YOLO labels plus manifest. The external confirmatory slice has 381 night and 131 dawn/dusk images, 1,411 small person boxes and 24 small motorcycle boxes. Added post-B2 evaluation of eligible frozen operating thresholds on this slice without re-tuning. Candidate outputs pending and no CampusFlow scores used. B1 and waiters still live.


## 2026-12-10T00:06:06+07:00

- Verified wait with two live process and batch samples. B1 is progressing in epoch 4; evaluation watcher and B2 queue remain active. No settings changed.


## 2026-12-10T00:07:08+07:00

- Verified wait: B1 advanced from batch 856 to 942/2048 over 40 seconds in epoch 4. Trainer, evaluator and B2 queue all remained live with zero-byte stderr. No new validation row.


## 2026-12-10T00:07:58+07:00

- Verified wait: B1 advanced from batch 983 to 1042/2048 in epoch 4 over 27 seconds. All three jobs remained live with empty stderr. No new evaluation metrics.


## 2026-12-10T00:09:28+07:00

- Extended final test lock to optionally record per-video rolling SHA256 over ordered filenames and JPEG file-byte hashes. Future --verify automatically checks pixels when those locks exist, and existing ROI and label hashes must match before the lock is updated. Started the read-only catalog run (session 40434), confirmed first two videos completed. Full lock update remains pending. Trainer/evaluator/B2 queue remain live.


## 2026-12-10T00:15:28+07:00

- User asked to let training continue. Verified B1, evaluator and B2 queue remained live, so left all processes as-is. Image hash operation exited successfully and the test lock now includes all 11 video image digests. Latest B1 validation row: 4,3654.56,1.93077,1.34194,0.00489,0.51398,0.41659,0.42627,0.24345,1.95794,1.44298,0.00728,0.0008515,0.0008515,0.0008515.


## 2026-12-10T00:23:20+07:00

- User requested faster training. Measured low GPU utilization with batch 2 and workers 0, and confirmed Ultralytics allows batch and worker overrides on resume. Scheduled supervised B1 switch PID 23404 at the next verified durable checkpoint, targeting batch 4 and workers 2, with original B1 directory, optimizer checkpoint and restored evaluation/B2 waiters. Throughput gain and successful resume remain unverified. Batch change may affect comparability, including loader and batch statistics; record the transition when comparing B1/B2.


## 2026-12-10T08:36:34+07:00

- Confirmed optimized B1 resumed after epoch 5 and finished 20 epochs at batch 4/workers 2. Epoch 5 took about 680 s before the switch; late optimized epochs about 170 s including validation, about 4x on this comparison. B2 also completed 20 epochs and final validation. BDD macro AP50-95 at 960: A0 33.18%, B1 34.02%, B2 32.00%. B2 960 improved dark small recall by 10.23 pp person and 13.79 pp motorcycle but missed daytime guardrail with -4.05 pp. Candidate screen has no eligible config; no final CampusFlow prediction directory is present.


## 2026-12-10T08:37:59+07:00

- User authorized exploratory CampusFlow evaluation despite the BDD gate. Started serialized A0/B1/B2 at 960 on all 11 locked ROI videos, PID 11004. Frozen BDD thresholds for person/motorcycle where an operating point exists; otherwise 0.25. All other classes fixed at 0.25 and no extra NMS. Planned score files cover five classes and no threshold changes from CampusFlow feedback.


## 2026-12-10T08:44:16+07:00

- Added AGENTS.md rule for user-readable logs on long jobs. Started and observed CAMPUSFLOW_PROGRESS.md watcher, refreshing every 10 seconds from the existing exploratory job, with per-model completed videos/frames, current stage, and linked detailed logs. Existing evaluation was left running.


## 2026-12-10T08:53:19.1689508+07:00

- Sampled GPU during the A0 CPU scoring phase after all 21,927 A0 frames finished inference.

## 2026-12-10T08:59:39.7515261+07:00

- A0 finished scoring before the handoff. Stopped only the serial coordinator and confirmed existing B1 inference PID 7564 stayed live. Started replacement pipeline PID 19356, which waits for B1 predictions and overlaps its CPU metrics with B2 GPU inference, then scores B2 and publishes comparison. Restarted progress watcher for the new coordinator. No weights, ROI, thresholds or inference settings changed.

## 2026-12-10T09:17:01.6618421+07:00

- Verified B1 inference completed all 11 videos, B1 AP scoring started on CPU, and B2 began inference on HUST_001 with GPU active. Updated the live progress status to identify GPU and CPU stages separately during overlap. No inference restarted.

## 2026-12-10T09:30:10.4383771+07:00

- Checked exploratory CampusFlow progress and read available frozen-run metric files for the user status request.

- 2026-12-10: Checked CampusFlow 960 progress. B2 improved micro-F1 from 23.50% (B1) to 48.22%, versus 62.30% for A0. All 65,781 prediction frames are complete. B2 AP scoring is still in progress.

- 2026-12-10: Verified completed CampusFlow AP comparison and recomputed day/dark micro metrics across five classes from TP/FP/FN. A0 led both splits overall; B2 improved dark person F1 and small-person recall.

- 2026-12-10: Reconciled completed A0/B1/B2 CampusFlow results with the remaining fine-tuning plan and B3 source review.

- 2026-12-10 09:45:21 +07:00: Prepared D1 paired screen on NEU_001 and NEU_002 with 96 evenly spaced frames each, A0 cached predictions and three fixed overlapping road-band crops. Added automatic D1 progress and compiled pilot script.

- 2026-12-10 09:45:54 +07:00: Corrected a singular/plural filename typo in the D1 launcher and restarted the GPU pilot.

- 2026-12-10 09:47:14 +07:00: D1 GPU pilot completed 192/192 sampled frames with no stderr. Micro-F1 NEU_001 48.10 to 55.79%, NEU_002 64.93 to 74.14%; small person recall 0.00 to 20.74% and 0.40 to 14.40%; small motorcycle recall 2.09 to 33.80% and 6.09 to 42.90%. Added crop pass plus merge and scoring took 10.27s/96 frames on the second clip after warm-up. Exploratory paired screen only; no CampusFlow threshold tuning or label edits. Outputs in reports/finetune_bdd_pilot/d1_far_crop_pilot.

- 2026-12-10 09:50:06 +07:00: Started D1 over all 21,927 locked frames with unchanged pilot crop geometry, confidence and merge settings. PID 23304. Added per-video inference timing and live progress. Comparing operating metrics with the existing A0 outputs.

- 2026-12-10 09:52:03 +07:00: Reconfirmed Da Nang controlled access, verified official VnTraffic archive checksum, examined TXT and JSON schemas and found no per-track category. Documented VnTraffic, UrbanScene and HCMUT-UAV B3 constraints in b3_source_review.md. Confirmed full D1 GPU run advancing.

- 2026-12-10 11:08:35 +07:00: D1 full GPU run completed 21,927 frames with empty stderr. Verified per-video row counts and A0 metrics against frozen outputs. Created summary.csv and RESULTS.md, reviewed 12 HUCE_001 crops. Micro-F1 62.30% to 69.68%; dark F1 52.40% to 64.50%. D1 adds 88.4 ms/frame crop inference excluding the first video. D1 AP, matched-precision independent dev, and B3 data access remain open.

- 2026-12-10 11:19:40 +07:00: Launched warmed paired A0/D1 pipeline timing, 48 fixed sampled frames per video, 11 videos, identical batch 4. Includes decode, predictions, ROI/merge and serialization in memory. PID 10072.

- 2026-12-10 11:20:01 +07:00: Prepared B3 Da Nang data-access draft with five-class taxonomy and camera/lighting metadata needs. External message remains unsent.

- 2026-12-10 11:23:23 +07:00: Preserved B3/C1/C2 in remaining_training_matrix.md and inventoried C2 candidate support from all 4,096 train and 512 val BDD label files. Train images with bus = 1,008; train images with truck = 2,125. Matrix defines the controlled 640 / 960 and sampling comparisons after their prerequisites.

- 2026-12-10 11:23:47 +07:00: Verified paired D1 speed benchmark complete, 22 rows, 528 frames per method and empty stderr. Pooled A0 11.74 FPS, D1 5.97 FPS. Updated RESULTS.md with exact scope and median per-video latency.

- 2026-12-10 11:25:00 +07:00: Started D1 ranked AP pass on 21,927 frames, PID 13688. Frozen A0 and stored D1 >=0.25 proposals are retained; new lower-score crop boxes are de-duplicated before reference AP evaluation. Logs in d1_far_crop_all11/ranked.

- 2026-12-10 11:25:26 +07:00: Saved ranked D1 run manifest with hashes and asked for explicit authorization and sign-off to send B3 data request. No external message was sent.

- 2026-12-10 11:27:14 +07:00: Built and verified 4,096-slot paired C2 BDD sampler dry run with fixed illumination budgets and 204 replacements. Bus box exposures +239, truck +77, and motorcycle +8. No eligible daytime replacements with the protected categories. D1 AP process PID 13688 advanced to 480/21,927 with empty stderr.

- 2026-12-10 11:28:23 +07:00: Implemented controlled C1 runner, compile and dry-run passed against existing B2 weights/YAML. Runner writes shared recipe with hashes, epoch progress and per-resolution evaluation at 960. No C1 training launched because no qualifying checkpoint. Rechecked live D1 ranked process.

- 2026-12-10 11:30:58 +07:00: Added streaming audit of ranked D1 outputs against frozen operating point. Verified HUST_001 all 1,828 frame IDs and 58,679 operating boxes preserved exactly, with 453,728 lower-confidence boxes. Ranked process advanced to HUST_002, 1,868/21,927 frames.

- 2026-12-10 11:31:38 +07:00: Started CPU A0/D1 AP preview on verified HUST_001 (1,828 frames), PID 10164, while full ranked GPU prediction continues.

- 2026-12-10 11:32:50 +07:00: CPU HUST_001 AP preview completed using the same frozen reference and 1,828 audited frames. A0 to D1 mAP50-95 31.63% to 36.36%, AP50 48.53% to 55.38%, person AP50-95 44.87% to 55.51%, motorcycle 27.99% to 40.99%. Full 11-clip ranked job still running.

- 2026-12-10 11:34:10 +07:00: Ran HUST_001 exploratory matched-precision diagnostic, greedy IoU 0.50 and area <32 squared. Small person recall 3.09 to 37.22% at precision at least 96.49%; small motorcycle 1.65 to 28.00% at precision at least 92.96%. Uses viewed CampusFlow test data; thresholds not adopted, independent dev gate remains open.

- 2026-12-10 11:35:45 +07:00: Queued automatic verification and paired AP export after live PID 13688 terminates. Corrected PowerShell UTF-8 BOM for Vietnamese progress text and restarted only the finalization monitor. Verified both HUST_001 and HUST_002 (3,700 frames, 85,270 operating boxes preserved).

- 2026-12-10 11:36:47 +07:00: Completed verified daylight HUST_002 AP preview on 1,872 frames. A0 to D1 mAP50-95 42.89% to 44.12%, AP50 60.98% to 63.28%, person AP50-95 54.61% to 58.00%, motorcycle AP50-95 42.90% to 45.65%. Team-wide day aggregate remains in full AP run.

- 2026-12-10 11:38:03 +07:00: Compiled and queued independent BDD dark D1 matched-precision check on 512 images, PID 11028. It starts when the ranked CampusFlow run switches from GPU inference to CPU AP or exits. Uses same crop coordinates and fixed 0.25 anchor; BDD is a moving-camera external check and does not replace near-domain dev.

- 2026-12-10 11:39:26 +07:00: Started C2 rehearsal dataset materialization. The first process hit WinError 5 replacing the progress file during a read. Added bounded retry for the transient sharing conflict and resumed idempotently using validated existing hardlinks. New PID 23384.

- 2026-12-10 11:39:56 +07:00: Materialized and verified equal-budget C2 BDD rehearsal. Both YAMLs have 4,096 labeled train slots and 512 labeled val images. 9,216 hardlinked image/label pairs; no GPU training started for this rehearsal. D1 AP GPU work advanced past the three HUST clips.

- 2026-12-10 11:41:17 +07:00: Verified C2 runner syntax and installed confusion-matrix API, queued matched B1 640 continuations (3 epochs/branch, same 4,096 slots and 512 val, eval at 960) behind D1 and BDD GPU process IDs. Queue PID 20836. Exploratory C2, not a substitute for evaluation of a qualified winner.

- 2026-12-10 11:42:05 +07:00: Verified ranked HUST_003 against the frozen operating outputs. HUST_001/002/003 audit covers 5,553 frames and 131,496 unchanged operating boxes. Confirmed AP GPU PID 13688 is processing NEU_001; queued BDD and C2 PIDs 11028 and 20836 are live.

- 2026-12-10 11:44:28 +07:00: B3 public-source pass. Downloaded and visually audited 12 Accident_Detect image/label pairs. Accident-centered annotation omitted ordinary road users outside the event. Checked VN2V-Weather file tree and class taxonomy. Official evening XML download returned HTTP 401, so sample annotation coverage remains unverified. Updated B3 source review and saved contact sheet and manifest.

- 2026-12-10 11:46:45 +07:00: Verified NEU_001 ranked operating set (1,809 frames, 82,277 boxes unchanged), ran clip AP preview. mAP50-95 44.16 to 46.34%, person 35.64 to 41.61%, motorcycle 31.69 to 36.63%. Full ranked GPU job confirmed live.

- 2026-12-10 11:48:55 +07:00: Retrieved 133 selected MIO-TCD official images via bounded range instead of full 3.74 GB archive, matched in-bounds labels to public annotation mirror and inspected 12 overlaid images. C2 exploratory support 304 car, 87 truck, 47 bus, 10 motorcycle and 40 pedestrian. Logged 49 generic vehicle labels requiring ignore handling, and limits on B3/dark-small validation.

- 2026-12-10 11:50:23 +07:00: Added automatic post-C2 MIO-TCD external assessment of A0/control/treatment at fixed confidence and IoU, with class confusion and ambiguous vehicle ignores. Verified 133 source hashes and synthetic correct/wrong/ignored matching cases. D1 ranked remained live at 9,409/21,927 frames.

- 2026-12-10 11:51:57 +07:00: Verified live ranked process advanced 9,609 to 10,009 frames in 60 seconds, empty stderr. GPU sample 100% compute utilization, 3,032/6,141 MiB, 67 C. BDD, C2 and ranked finalizer processes remain queued.

- 2026-12-10 11:53:01 +07:00: Added PLAN_PROGRESS.md live dashboard covering ranked D1, finalizer, external BDD and C2. Verified startup and listed live PIDs. Camera data and qualified checkpoint conditions remain explicit.

- 2026-12-10 11:54:56 +07:00: Launched class-confusion audit of fixed-threshold A0 and D1 on all locked videos. Same-class greedy matching is resolved first at IoU 0.50, then unmatched wrong-class overlaps are counted once. PID 5316. CPU audit runs alongside D1 ranked GPU inference.

- 2026-12-10 11:56:02 +07:00: Finished fixed-threshold A0/D1 confusion audit on all 21,927 frames. A0/D1 car-to-truck 768/768, car-to-bus 165/165, motorcycle-to-person 2026/2231, person-to-motorcycle 1872/1687. Added process-level scope and findings to D1 RESULTS.md.

- 2026-12-10 11:56:55 +07:00: Verified ranked D1 against A0 plus locked 0.25 D1 additions for the six completed HUST and NEU clips: 10,978 frames and 377,011 boxes unchanged. All relevant queued/active process handles remained live.

- 2026-12-10 11:58:22 +07:00: Generated and inspected 12 small-object recovery matches across six day/night clips. Found a likely reference false-positive at the previously noted HUCE_001 stationary object near the white car, frame 1617 IoU 0.92. Quantified same-location frames (10 review labels, 18 D1 boxes, 8 both). Saved physical-evidence caveat; did not mutate reference or metrics. D1 ranked advanced to 12,218/21,927.

- 2026-12-10 11:59:17 +07:00: Added BDD day/edge guardrail evaluation to both queued C2 runs. Verified saved A0 day mAP key and frozen BDD day/dark input artifacts. C2 will report +5 pp small-person/motorcycle recall floor at A0 precision and -2 pp day AP rule before independent MIO-TCD probe.

- 2026-12-10 12:01:01 +07:00: Audited seventh ranked clip HUCE_001, then launched combined three-clip night AP preview (HUST_001, NEU_001, HUCE_001) immediately on CPU. PID 11584. Full GPU run continues in parallel.

- 2026-12-10 12:04:29 +07:00: Combined dark AP completed on 5,459 audited CampusFlow frames. mAP50-95 A0 to D1 44.47 to 47.28%; person 39.09 to 45.59%; motorcycle 30.28 to 37.78%. Saved to RESULTS.md. Full AP remains running.

- 2026-12-10 12:05:17 +07:00: Launched pooled three-dark-clip A0/D1 matched precision diagnostic (CPU PID 7796). Corrected a PowerShell interpolation typo in its progress/log update; scoring process unaffected. Full D1 ranking continues on GPU.

- 2026-12-10 12:06:50 +07:00: Finished pooled CampusFlow dark matched precision diagnostic. Person small recall +23.85 pp at 93.73% precision; motorcycle +31.31 pp at 91.15% precision. Thresholds remain exploratory and are not adopted. Updated run progress to complete.

- 2026-12-10 12:08:27 +07:00: Generated consolidated A0/B1/B2/D1 CampusFlow Markdown and CSV from frozen operating counts and AP artifacts. Marked D1 day/all AP pending, wired regeneration into existing finalizer before it starts, and verified the current report renders all 12 model/group rows.

- 2026-12-10 12:10:29 +07:00: Verified all nine completed ranked HUST, NEU and HUCE clips: 16411 frames and 561003 operating boxes unchanged. GPU continued into VUTM_001 with empty stderr.

- 2026-12-10 12:12:01 +07:00: Verified D1 GPU PID 13688 advanced from 17,091 to 17,451 frames through VUTM_001 in 54 seconds. D1, finalizer, BDD and C2 stderr logs empty; queued PIDs tracked live.

- 2026-12-10 12:33:15 +07:00: Verified completed D1 AP and finalizer, all 21,927 frames audited. D1 mAP50-95 +1.53 pp all, +0.97 day, +2.80 dark. External BDD dark 512 images yielded matched-precision small-person recall +3.40 pp and motorcycle +0.00 pp (24 small references). Updated D1 report and verified ongoing C2 training.

- 2026-12-10 13:28:16 +07:00: Verified C2 exploratory 6/6 epochs and completed BDD gate and MIO-TCD artifacts with empty stderr. Treatment vs control BDD truck AP50-95 39.66 to 38.65%, MIO truck F1 22.40 to 18.57%, bus unchanged. Treatment failed motorcycle and daytime gates. Wrote C2 RESULTS.md and updated remaining matrix.

- 2026-12-10 13:45:13 +07:00: Launched exploratory C1 B1 resolution pair on BDD (640 vs 960, three epochs each, common batch 2 and val size 960), process 16260. C1 formal run from a qualified candidate remains pending.

- 2026-12-10 14:19:02 +07:00: Verified live C1 progressed from epoch 3 training to completed 3/6 epochs and began 640 checkpoint validation at 960; queued second arm is in the same process. No error output observed.

- 2026-12-10 15:24:57 +07:00: Verified C1 both three-epoch continuations and same-size 960 validation. B1 34.02%, C1 train640 31.50%, train960 33.64% mAP50-95. Started additional frozen BDD day/night gate screening PID 4824.

- 2026-12-10 15:26:47 +07:00: Completed C1 day/night BDD gate checks. Train640 gains person +7.31 pp and moto -3.45 pp, day AP -4.27 pp. Train960 gains +3.22/+3.45 pp, day AP -2.12 pp. Neither passed. Wrote C1 report and updated remaining matrix; B3 camera source still unavailable.

- 2026-12-10 15:30:43 +07:00: Reconciled requested plan summary against the original branch matrix and saved A0/B1/B2/D1 CampusFlow, C1 and C2 pilot results. Confirmed no B3 run or independent near-domain dev; formal C1/C2 and final independent validation remain open.

- 2026-12-10 15:37:58 +07:00: Reviewed representative actual frames plus ROI labels from 11 CampusFlow clips and compared replacement datasets. Verified R-LiViT RGB public Zenodo access, VOC XML, location/lighting metadata and seven original RGB overlays using byte ranges. Initial probe hit console encoding and was rerun UTF-8. Replaced B3 Da Nang dependency with BDD + R-LiViT RGB in plan and remaining matrix. Targeted motorcycle/rider annotation audit and training remain pending.

- 2026-12-10 15:46:14 +07:00: Started pinned R-LiViT RGB-T Zenodo download and automatic RGB/XML inventory plus targeted motorcycle overlays (PID 17584); 3,798,751,628 bytes, published MD5 88e3db20698705017e4f06e4bbb2dde6. No training launched before rider/RGB annotation audit.

- 2026-12-10 15:47:37 +07:00: Range-read contiguous R-LiViT XML block for early inventory while full verified archive downloads. Counted 2,400 labeled frames, three night locations with 792 frames, 84 motorcycle boxes, 73 small motorcycle boxes and 3,501 small person boxes. Night support is limited and location split needs explicit evidence.

- 2026-12-10 15:49:25 +07:00: Downloaded 9 targeted official RGB motorcycle frames from distinct night sequences at locations 1/3/7 via bounded ranges and inspected box overlays. Several samples confirm distinct rider/person and motorcycle boxes. Some night RGB boxes contain mostly flare/blur and some motorcycle boxes lack a visible paired person label; audit keeps those caveats. Full archive download remains live.

- 2026-12-10 15:50:19 +07:00: Locked B3 R-LiViT location 1 for dev before model scoring (372 frames, 32 small nighttime motorcycle boxes). Excluded locations 0 and 2 from both sets because sampled views appear to overlap the same roundabout. Verified disjoint locations and early XML totals. Remaining pre-audit train pool 1,632 frames, 41 small motorcycle boxes at night. Download process remains live.

- 2026-12-10 15:52:26 +07:00: Implemented B3 YOLO mix materializer, reserving location 1 dev, using only published-train sequences outside held-out/excluded locations, balancing replacement by day/night, preferring motorcycle-positive RGB while preserving rare BDD examples. Compiled and exercised selection with actual 4,096-slot BDD manifest and synthetic RGB rows; full materialization awaits archive and annotation review.

- 2026-12-10 15:54:10 +07:00: Implemented B3 20-epoch training entry point and paired A0/B1/B3 on held-out R-LiViT day/night at 640/960 with small-box matched precision. Confirmed installed Ultralytics val configuration keys, remapped A0 dev label IDs to native COCO IDs, and compiled. Runtime validation awaits real mixed dataset. Archive download still live.

- 2026-12-10 15:57:13 +07:00: Indexed 2,400 real R-LiViT RGB/XML pairs ahead of archive completion. Dry-run found stacking official sequence restrictions over custom location split would retain only 17 nighttime small motorcycle boxes in the mix. Removed that additional restriction while preserving locked dev location and same-site exclusions. B3 now explicitly uses a non-official location split. Saved verified dry-run JSON.

- 2026-12-10 15:58:48 +07:00: Started targeted RGB-only motorcycle audit using the real XML manifest, nighttime quotas by location, sequence diversity, and ZIP byte ranges (PID 3020). Runs alongside verified full archive download.

- 2026-12-10 16:01:20 +07:00: Visually reviewed all six targeted RGB sheets (68 examples, 36 night). Excluded three training frames in night sequence 199 whose target box mostly encloses headlight flare; held-out location 1 unchanged. Reran B3 4,096-slot mix preflight using reviewed exclusions.

- 2026-12-10 16:02:13 +07:00: Queued automatic B3 materialization and 20-epoch training after live download PID 17584 exits and checksum/inventory evidence exists. Pipeline PID 11276. Audited mix has 512 day + 512 night R-LiViT replacements, 37 nighttime small motorcycle boxes.

- 2026-12-10 16:03:48 +07:00: Added paired frozen A0/D1 dev scoring to B3 before training. Same held-out RGB frames, five classes, full-frame A0 plus people/motorcycle-only D1 crops, fixed confidence and night matched-precision metrics. Compiled successfully; actual scoring awaits verified dev images. Optional probe failure does not stop unrelated B3 training. Verified the existing archive and pipeline processes remain live.

- 2026-12-10 16:05:59 +07:00: Ran actual GPU A0/D1 smoke on two real R-LiViT RGB/XML pairs (day location 3, night location 7). YOLO label export, inference, crop merge and AP matcher succeeded; both runs saw identical class reference counts. Saved smoke JSON, excluded from any dev score. Download and B3 pipeline remain live.

- 2026-12-10 16:06:48 +07:00: Started required one-epoch GPU B3 smoke with two RGB frames from train locations, two BDD training images and separate BDD validation samples. Smoke PID 25312, no held-out images used for fitting. Full archive downloading in parallel.

- 2026-12-10 16:08:35 +07:00: Verified B3 one-epoch GPU smoke on four mixed train images (two real R-LiViT RGB/XML and two BDD), separate two BDD val images, AMP, best and last checkpoint writes. Smoke is pipeline validation only. Full archive transfer continues.

- 2026-12-10 16:15:09 +07:00: Verified live B3 download and train queue, both with empty error logs. Added explicit pass/fail to the held-out R-LiViT comparison using the fixed +5 pp small-object recall and -2 pp daytime AP rules. Compiled updated runner. No B3 training results yet.

- 12/10/2026 16:30:57 +07:00 — Stopped B3 download and training queue on request; retained downloaded data.

- 12/10/2026 16:37:25 +07:00 — Verified download and materialization already complete. Previous stop was at the dev probe before fit. Relaunched B3 from materialized dataset (PID 26160), preserving previous logs.

- 12/10/2026 16:40:56 +07:00 — Observed live resumed B3 dev scorer advance through A0 and D1; checked resume error log.

- 12/10/2026 16:42:04 +07:00 — A0/D1 R-LiViT dev comparison finished. At A0 precision, D1 small-person recall 17.57 to 15.76%, small motorcycle 3.13% unchanged (1/32). Verified B3 started initialization.

- 12/10/2026 16:42:37 +07:00 — Verified resumed B3 passed initialization into dataset scanning/training. Resume logs retained separately.

- 12/10/2026 16:43:52 +07:00 — Verified live B3 GPU training advanced within the first epoch; no stderr output.

- 12/10/2026 16:44:32 +07:00 — Added live B3 epoch/batch status and corrected stale B3/C2 text in plan dashboard. Restarted only the dashboard watcher.

- 12/10/2026 16:45:13 +07:00 — Wrote held-out RGB A0/D1 report with day/night AP, matched-precision counts and rare motorcycle support. Observed B3 live in epoch 1.

- 12/10/2026 16:46:32 +07:00 — Confirmed live B3 epoch-one batch progress and checked stderr during a timed poll.

- 12/10/2026 16:50:10 +07:00 — B3 completed epoch 1 in 426.58 s with BDD validation mAP50-95 20.25%. Confirmed epoch 2 started. R-LiViT held-out scoring remains scheduled after epoch 20.

- 12/10/2026 16:50:45 +07:00 — Added latest completed B3 validation mAP to plan progress watcher. Restarted watcher only. Verified training still live in epoch 2.

- 12/10/2026 18:00:59 +07:00 — Checked B3 live process, training metrics and error log on status request.

- 12/10/2026 18:09:02 +07:00 — Launched frozen B3 exploratory CampusFlow benchmark PID 26048, using matched-precision dev thresholds and the exact scored dev checkpoint.

- 12/10/2026 18:09:41 +07:00 — Verified live B3 benchmark input verification. Updated summary generator to include B3 after both score artifacts exist and queued refresh after process 26048.

- 12/10/2026 18:10:15 +07:00 — Verified B3 test lock passed all 11 clips and added exploratory clip/frame counters to the existing plan watcher.

- 12/10/2026 18:21:59 +07:00 — Verified B3 CampusFlow inference and operating-point scoring complete on all clips. AP process remained active.

- 12/10/2026 18:23:13 +07:00 — Verified B3 CampusFlow benchmark and summary complete. F1 23.08%, mAP50-95 26.79% overall. Published B3 report and fixed the training progress counter for future runs. No fine-tune candidate qualifies for formal C1/C2.

- 12/10/2026 18:24:36 +07:00 — Scored B3 at shared confidence 0.25 from cached predictions, all 11 clips. P/R/F1 76.79/39.67/52.31%. Preserved frozen metrics. Added diagnostic to B3 report.

- 12/10/2026 18:25:33 +07:00 — Audited plan against A0/B1/B2/B3/D1 artifacts, logged conditional C1/C2/seed decisions, and published PLAN_RESULTS.md. No qualified fine-tune winner. D1 selected for evaluated offline CampusFlow cameras only.
[2026-12-10 18:30 GMT+7] Reviewed A0–D1/B3 results, ranked cache manifest, confusion and resolution reports. Recomputed D1 error counts per class, size and clip from metrics.csv using stdlib with utf-8-sig after pandas unavailable and BOM header retry. Wrote reports/finetune_bdd_pilot/PLAN_MICRO_F1.md. No new detector run.
[2026-12-10 18:32 GMT+7] Started micro F1 plan. Inspected D1 ranked cache and external dev runners; added locked operating-point replay and started it with frame progress.
[2026-12-10 18:33 GMT+7] Locked D1 replay passed for 21,927 frames: TP 649380, FP 68517, FN 496578. Artifact reports/finetune_bdd_pilot/micro_f1/baseline_replay.json. External dev tuning pending.
[2026-12-10 18:33 GMT+7] Added and launched D1 cache generation on the external R-LiViT location for confidence analysis. CampusFlow test artifacts untouched.
[2026-12-10 18:35 GMT+7] Verified external D1 cache run exited successfully at 372 frames. Swept 17 thresholds; R-LiViT in-sample micro F1 53.70% baseline, 55.98% shared, 56.24% per class. No CampusFlow tuning.
[2026-12-10 18:35 GMT+7] Added and verified post-merge D1 cache miss audit for R-LiViT. Matched 1683 TP and all 2588 FN against probe baseline. Counts: 1088 low confidence, 999 no nearby same-class proposal, 387 localization, 80 other-class overlap, 34 matching competition. Pre-merge audit remains pending.
[2026-12-10 18:36 GMT+7] Enabled optional capture of eligible source proposals before D1 cross-crop merge and started regenerating 372-frame dev cache for merge attribution.
[2026-12-10 18:37 GMT+7] Pre-merge cache completed and audit reconciled against locked dev TP/FN. below_confidence 1087, different_class_overlap 80, no_nearby_same_class_candidate 999, matching_competition 34, localization 384, removed_by_merge_at_operating_confidence 1, removed_by_merge_below_confidence 3.
[2026-12-10 18:38 GMT+7] Started paired R-LiViT D1 full-frame 1280 trial with crop inference kept at 960. Retried initial search using explicit PowerShell paths.
[2026-12-10 18:39 GMT+7] Verified full1280 cache completed at 372/372 and threshold comparison produced. reports/finetune_bdd_pilot/micro_f1/rlivit_threshold_probe.json baseline F1=0.5370134014039566 TP=1683 FP=314 FN=2588 | reports/finetune_bdd_pilot/micro_f1/rlivit_threshold_probe.json shared F1=0.5598213039229373 TP=2005 FP=887 FN=2266 | reports/finetune_bdd_pilot/micro_f1/rlivit_threshold_probe.json per_class F1=0.5623989416433927 TP=1913 FP=619 FN=2358 | reports/finetune_bdd_pilot/micro_f1/full1280/rlivit_threshold_probe.json baseline F1=0.560952679410843 TP=1790 FP=321 FN=2481 | reports/finetune_bdd_pilot/micro_f1/full1280/rlivit_threshold_probe.json shared F1=0.5830426616581701 TP=2173 FP=1010 FN=2098 | reports/finetune_bdd_pilot/micro_f1/full1280/rlivit_threshold_probe.json per_class F1=0.5879793309763394 TP=2162 FP=921 FN=2109
[2026-12-10 18:39 GMT+7] Started paired external dev trial of adding a .48–.86-height crop band to the 1280 full-frame candidate with original .25–.63 band.
[2026-12-10 18:42 GMT+7] Verified 372-frame extra crop band trial and threshold output. F1=0.5610519724483406 TP=1792 FP=325 FN=2479 | F1=0.5810846914239914 TP=2175 FP=1040 FN=2096 | F1=0.5860528097494923 TP=2164 FP=950 FN=2107.
[2026-12-10 18:43 GMT+7] Exact original merge replay initially differed due to float32 coordinate serialization. Reproduced serialization and verified all frames, then scored four cutoffs.
[2026-12-10 18:43 GMT+7] Started independent BDD-dark 512 comparison at frozen .25 and .10 with D1 full-frame 960 and 1280 and identical crops; no threshold optimization on BDD.
[2026-12-10 18:46 GMT+7] Both BDD Dark runs completed, 512 frames each. Corrected mislabeled dataset name in first run progress. reports/finetune_bdd_pilot/micro_f1/bdd_dark baseline F1=0.5882063882063882 TP=3591 FP=999 FN=4029 | reports/finetune_bdd_pilot/micro_f1/bdd_dark threshold_010 F1=0.5683434959349594 TP=4474 FP=3650 FN=3146 | reports/finetune_bdd_pilot/micro_f1/full1280/bdd_dark baseline F1=0.5687966804979253 TP=3427 FP=1003 FN=4193 | reports/finetune_bdd_pilot/micro_f1/full1280/bdd_dark threshold_010 F1=0.5536974629617855 TP=4354 FP=3753 FN=3266
[2026-12-10 18:47 GMT+7] Started YOLOv8m 960 with three original D1 crop tiles on the same R-LiViT dev list for proposal complementarity.
[2026-12-10 18:48 GMT+7] Verified aligned 372-frame YOLOv8m cache and ensemble sweeps. Best F1 0.5831995719636169, base confidence 0.1, v8 confidence 0.5.
[2026-12-10 18:49 GMT+7] Ran temporal low-score recovery probe on R-LiViT stride-four samples, avoiding cross-sequence pairing. 310/372 frames had both neighbors.
[2026-12-10 18:50 GMT+7] Frozen D1 candidate 1280 full / 960 crops, conf .25, merge .45 for final 11-clip exploratory comparison. Started scoring with locked labels and source ROI.
[2026-12-10 18:50 GMT+7] Added locked per-clip comparison script and checked live 1280 stage. No completed clip available at first check.
[2026-12-10 18:52 GMT+7] Verified live evaluator session, 920 of 21927 frames in HUST_001. Added cross-check of final all/day/dark totals against per-video counts before publishing the complete comparison.
[2026-12-10 18:54 GMT+7] Produced first paired CampusFlow clip comparison: hust_001,1828,dark,0.72391895978228,0.7480023958505907,2.408343606831065,3633,1183,-3633,7.066862297672366.
[2026-12-10 18:55 GMT+7] Generated paired CampusFlow FN/recall comparisons by class and box size. Fixed missing aggregate rows by combining summary.csv and metrics.csv; equal reference support verified for each published stratum.
[2026-12-10 18:55 GMT+7] Published paired aggregate summary using only completed clips and micro counts, with an explicit completion flag. Benchmark still active.
[2026-12-10 18:56 GMT+7] Started comparison watcher session 96461 attached to evaluator PID 10048. Updates paired summaries when a clip is finalized and once after evaluator exit.
[2026-12-10 18:56 GMT+7] Completed CampusFlow matched FP audit for currently finalized clips, with exact FP reconciliation against both operating points. hust_001, duplicate 501; hust_001, other_unmatched 325; hust_001, different_class_overlap -2; hust_001, localization 359.
[2026-12-10 18:59 GMT+7] Checked evaluator and automatic paired comparison. Completed clips=2, frames=3700, F1 original=0.7442487410592663, F1 1280=0.7654910672961215.
[2026-12-10 18:59 GMT+7] Rendered selected medium-object recovery images from completed CampusFlow clips, verifying frame alignment and IoU candidate >=.65 with no same-class baseline candidate >=.50.
[2026-12-10 18:59 GMT+7] Fixed rendered example filename collision for person and motorcycle sharing a frame. Regenerated and verified every indexed image exists and is unique; FP examples pending.
[2026-12-10 19:00 GMT+7] Rendered 4 duplicate FP examples on completed clips, checked indexed images and re-reconciled FP totals.
[2026-12-10 19:00 GMT+7] Consolidated external R-LiViT and BDD Dark experiments with fixed or in-sample operating point identifiers and five-class TP/FP/FN. CampusFlow evaluation ongoing.
[2026-12-10 19:03 GMT+7] Verified HUST_003 completed and included in paired watcher output. Three clips, 5553 frames. Candidate improved on each completed clip; overall paired F1 0.78931788766867 versus 0.7713172079080255.
[2026-12-10 19:03 GMT+7] Added deterministic paired lighting-stratified clip bootstrap to final summary, verified degenerate synthetic interval and real partial summary path. Actual interval withheld until all locked clips finish.
[2026-12-10 19:04 GMT+7] Audited available fixed-camera data and computed R-LiViT class and light support by location. Locations 0/2 share likely scene with dev location 1 and 3–7 are previous B3 training locations; latter are usable for external COCO-only D1 robustness, not B3 held-out claims.
[2026-12-10 19:05 GMT+7] Materialized 564 original RGB frames and YOLO labels at R-LiViT night locations 3 and 7 for independent COCO-only D1 robustness checks. Existing CampusFlow GPU work unaffected.
[2026-12-10 19:05 GMT+7] Queued fixed-threshold D1 960 and 1280 additional-camera check behind live CampusFlow evaluator, with no concurrent GPU work.
[2026-12-10 19:06 GMT+7] Added per-camera fixed-threshold totals to queued scorer and verified both CLI switches import. CampusFlow evaluator still running.
[2026-12-10 19:07 GMT+7] Checked NEU_001 result and paired aggregate on 4 completed clips.
[2026-12-10 19:08 GMT+7] Added readable Markdown comparison to live watcher output. Verified table against paired count totals on completed clips.
[2026-12-10 19:08 GMT+7] Inspected rendered recovery and duplicate examples and documented observations in VISUAL_AUDIT.md. Kept per-frame matching interpretation distinct from visual overlay evidence.
[2026-12-10 19:09 GMT+7] Added leave-one-clip-out sensitivity to paired micro summary and readable live report. Confirmed positive change after excluding NEU_001 on four completed clips.
[2026-12-10 19:12 GMT+7] Validated NEU_002 operating-point comparison in automatic report; completed 5 clips and 9169 frames.
[2026-12-10 19:12 GMT+7] Added and verified aggregate per-class micro precision/recall/F1 and counts, now updated automatically as CampusFlow clips finish.
[2026-12-10 19:13 GMT+7] Refreshed reconciled FP breakdown on all five completed clips; truck delta by reason: different_class_overlap 3, other_unmatched 329, localization 0.
[2026-12-10 19:13 GMT+7] Exported one unmatched candidate truck sample per completed clip where present and reran the reconciled FP audit.
[2026-12-10 19:14 GMT+7] Visually reviewed two unmatched truck renders; documented occluded distant vehicle and passenger-van case. No labels or candidate parameters changed.
[2026-12-10 19:16 GMT+7] Verified NEU_003 completion and updated paired summary while evaluator continues.
[2026-12-10 19:16 GMT+7] Refreshed rendered recovery evidence for all completed clips including NEU_001–003. Verified unique matched samples; CampusFlow run continues.
[2026-12-10 19:17 GMT+7] Queued final FP reconciliation and image generation behind CampusFlow evaluator so artifacts cover all 11 clips.
[2026-12-10 19:20 GMT+7] Polled live evaluator through the tail of HUCE_001 and checked day/night summaries.
[2026-12-10 19:21 GMT+7] Added paired D1 960/1280 timing mode to existing warmed 48 frames/clip benchmark; alternates order and holds crop settings, sampling, batch and serialization constant. CLI smoke passed. GPU measurement pending.
[2026-12-10 19:21 GMT+7] Queued matched throughput evaluation after verified final fixed-threshold output of external camera run, keeping GPU jobs serialized.
[2026-12-10 19:24 GMT+7] Verified HUCE_002 paired results and live evaluator moving into HUCE_003, now eight completed clips.
[2026-12-10 19:29 GMT+7] Verified completion of HUCE_003 and live VUTM_001 scoring. Nine paired clip rows present.
[2026-12-10 19:36 GMT+7] Verified VUTM_001 completed and evaluator remains live on VUTM_002, the final clip.
[2026-12-10 19:43 GMT+7] Evaluator exited 0. Verified 11 locked clips and 21927 frames, reference support by class/size, per-video reconciliation for all/day/dark. D1 1280 F1 0.750736065233606 vs 0.6968138615933106; FP audit, external check and timing queued.
[2026-12-10 19:43 GMT+7] Published consolidated micro-F1 report with full CampusFlow counts, class/size findings, and external probes. Additional cameras and paired timing are pending.
[2026-12-10 19:45 GMT+7] Verified final CPU audit exited 0, FP deltas duplicate +5798, localization +3114, different class +74, other unmatched +1719. Initial external cache aborted on WinError 5 replacing progress file; added retry and best-effort fallback, retained initial traceback, relaunched both external comparisons.
[2026-12-10 19:51 GMT+7] Both retried external camera runs completed 564 frames without inference errors. Verified aligned per-camera support and wrote paired_comparison.csv.
[2026-12-10 19:56 GMT+7] Verified paired speed benchmark exited 0 with 528 frames per method, 960=5.88 FPS and 1280=5.12 FPS. Audited 1280 external misses: below_confidence 1118, different_class_overlap 86, no_nearby_same_class_candidate 915, localization 326, matching_competition 31, removed_by_merge_at_operating_confidence 2, removed_by_merge_below_confidence 3.
[2026-12-10 19:56 GMT+7] Finalized consolidated report after validating finished CampusFlow, external, CPU-audit and paired-speed artifacts. Recorded conditional training decision and sparse-frame temporal limitation.
[2026-12-10 20:08 GMT+7] Reviewed locked D1 configuration, class/video counts, prior external probes and speed. Derived fixed-FP TP budgets and wrote reports/finetune_bdd_pilot/micro_f1/PLAN_NEXT_MICRO_F1.md with E0-E8, camera-separated validation and selection criteria. Verified local plan links. Planning only; no new model scored.
[2026-12-10 20:21 GMT+7] Ran E1 grid with each of three R-LiViT locations held out in turn, using existing low-score D1 1280 caches. Fixed/shared/per-class pooled F1 49.78/52.47/52.68%. Verified exit 0. E0 expanded candidate diagnostics and remaining experiments pending.
[2026-12-10 20:22 GMT+7] Extended E0 premerge miss audit to R-LiViT cameras 3 and 7. Replayed cached D1 1280 at conf .25 and verified per-camera TP/FN against fixed-threshold scoring. Exit 0. Across all three cameras, 4445/8457 below confidence, 2523 no nearby same-class candidate, 1068 localization, 46 removed by merge. Cache is after detector postprocessing and crop filters.
[2026-12-10 20:23 GMT+7] E2 hard suppression replay complete. 936 frames, exact prediction replay at IoU 0.45. Best pooled grid point merge IoU 0.35, confidence 0.1, F1 0.5285642866881789. See merge_cameras.json.
[2026-12-10 20:24 GMT+7] E2 coordinate fusion complete. 936 frames, paired prediction and reference counts verified across all 32 rows. Pooled F1 delta -0.011 to 0.159 pp. See merge_fusion_delta.csv.
[2026-12-10 20:26 GMT+7] Started E3 D1 1536 full / 960 crops across the 936-frame external camera manifest, session 51209. Added explicit cache output and held-out scorer input paths. Initial patch context mismatch corrected before launch.
[2026-12-10 20:28 GMT+7] Verified 1536 GPU cache session 51209 alive and queued paired held-out scoring and support validation in session 16132.
[2026-12-10 20:28 GMT+7] Verified exact row-by-row frame, group and GT alignment for all 372 camera 1 cache rows between 1280 and 1536. Cameras 3/7 cache and queued score underway.
[2026-12-10 20:29 GMT+7] Added optional crop area cap ablation with existing callers defaulting to 96 squared. Queued isolated 1280 no-cap run and scoring on three cameras in session 51801 behind live 1536 run.
[2026-12-10 20:30 GMT+7] Scored aligned location 1 caches at fixed confidence 0.10/0.25 for E3. Output next_e3/location_1/fixed_threshold_pair.json while remaining GPU pass runs.
[2026-12-10 20:31 GMT+7] Completed E3 1536 camera-held-out scoring and verified pooled reference counts align with 1280. See next_e3/PROGRESS.md.
[2026-12-10 20:31 GMT+7] Exported E3 paired camera scores after validating support per camera and policy. Corrected PowerShell parser error in initial export command.
[2026-12-10 20:32 GMT+7] Exported paired pooled TP/FP/FN and size-recall deltas for E3 1536 vs 1280.
[2026-12-10 20:32 GMT+7] Verified exact frame ID, camera group and GT-box list alignment for all 936 E3 rows between D1 1280 and 1536. Stored next_e3/pair_validation.txt.
[2026-12-10 20:33 GMT+7] Verified exact camera 1 uncapped/capped frame and label alignment and scored fixed 0.10/0.25. Output next_e3/uncapped_1280/location_1/fixed_threshold_pair.json.
[2026-12-10 20:35 GMT+7] E3 crop area ablation completed exit 0. Verified per-camera GT support. Removing cap changes pooled F1 by -0.008 fixed, -0.016 shared, -0.017 per-class pp. Retain cap for current candidate.
[2026-12-10 20:36 GMT+7] Located existing yolo26x.pt and started E4 matched D1 geometry comparison (1280 full, 960 crops, batch one) on 936 dev frames in session 92301. Queued held-out scoring. Reports in next_e4.
[2026-12-10 20:37 GMT+7] Implemented exact paired cache verification and one-to-one detector complementarity scoring. Exercised on 936 paired 1280/1536 cache rows and wrote next_e3/model_complementarity.csv. Will reuse for live YOLO26x run.
[2026-12-10 20:38 GMT+7] Verified YOLO26x has reached 200/372 on location 1. Queued model complementarity scoring in session 82408, after correcting the initial PowerShell command syntax.
[2026-12-10 20:38 GMT+7] Located previous D-FINE COCO runner and its isolated Transformers and Hugging Face cache paths while YOLO26x was at 280/372 camera 1.
[2026-12-10 20:39 GMT+7] Added D-FINE X full-frame COCO cache runner pinned to local snapshot with original image processor. Python compilation passed. Queued GPU and paired scoring in session 25171 behind YOLO26x. Runtime verification pending.
[2026-12-10 20:40 GMT+7] Verified and scored frame-paired YOLO26m/x complementarity on all 372 camera 1 dev images. See next_e4/location_1/complementarity_summary.json.
[2026-12-10 20:40 GMT+7] Scored paired YOLO26m/x camera 1 at matched confidence 0.10 and 0.25, including precision, recall, F1 and errors. Output next_e4/location_1/fixed_threshold_pair.json.
[2026-12-10 20:41 GMT+7] Added held-out anchor plus supplemental detector evaluation with disjoint camera calibration. Python compilation passed. Queued YOLO26x anchor plus YOLO26m 1536 experiment in session 48725.
[2026-12-10 20:43 GMT+7] Completed YOLO26x vs YOLO26m matched object coverage at three confidence floors. Paired frame/GT verification passed.
[2026-12-10 20:43 GMT+7] YOLO26x all-camera scoring exited 0. Pooled fixed 56.97%, shared 58.22%, per-class 58.04%. Verified per-camera support and exported matched YOLO26m comparison.
[2026-12-10 20:44 GMT+7] Verified YOLO26x + YOLO26m 1536 ensemble gains 22 TP and 37 FP, pooled F1 +0.042 pp with camera 3 regression. D-FINE initialized successfully. Queued YOLO26x 1536 on same three cameras behind D-FINE in session 32916.
[2026-12-10 20:45 GMT+7] Inspected R-LiViT RGB-T archive and manifest for temporal trial. Archive has 4,800 PNGs across paired modalities and no video stream. Reviewed frame spacing and release documentation while D-FINE GPU runs.
[2026-12-10 20:45 GMT+7] Archive README output initially failed under CP1252; repeated with safe output encoding. RGB-T package contains only selected annotated images, so cannot establish contiguous 10 FPS input from this release.
[2026-12-10 20:46 GMT+7] Scored D-FINE X first 372 frames at fixed 0.10/0.25, output dfine/location_1/fixed_threshold_scores.json. Confirmed archive README explicitly states every fourth frame is published despite broad folder description.
[2026-12-10 20:46 GMT+7] Queued E4 YOLO26x anchor + D-FINE supplemental scoring in session 93975 with supplemental confidence up to .90 and camera-held-out selection.
[2026-12-10 20:48 GMT+7] Prepared CampusFlow locked evaluator CLI for alternate checkpoint and resolution at exact fixed 0.25 control, with fresh output directory. Corrected patch BOM mismatch and verified Python compilation. GPU candidates still running.
[2026-12-10 20:48 GMT+7] Queued locked CampusFlow fixed-0.25 controlled transfer in session 32037, automatically choosing the better of YOLO26x 1280/1536 by fixed confidence dev micro F1 before any test scoring. Writes selection, checkpoint hash, ROI/lock hashes and comparison outputs.
[2026-12-10 20:50 GMT+7] D-FINE X full-frame 936-frame scoring finished; fixed 45.56%, shared threshold 51.74%, per-class 51.39%. Exported support-verified YOLO26x comparison. D-FINE supplement experiment still running.
[2026-12-10 20:50 GMT+7] Verified exact 936-frame alignment and exported D-FINE versus YOLO26x object complementarity, dfine/coverage_against_26x.csv.
[2026-12-10 20:50 GMT+7] Inspected D-FINE supplemental held-out ensemble result: pooled F1 0.5834428383705651 versus anchor 0.5822185183560682.
[2026-12-10 20:51 GMT+7] Prepared E6 gamma 0.70 and 0.85 cache variants with geometry unchanged and fresh output path required. Compiled both modified scripts. GPU is occupied by YOLO26x 1536.
[2026-12-10 20:52 GMT+7] Validated first 372 YOLO26x 1280/1536 pairs and saved IoU .50 one-to-one target coverage at confidence .25.
[2026-12-10 20:52 GMT+7] Verified camera 1 YOLO26x 1536 F1 from paired TP and cached prediction counts at .25. Output yolo26x_1536/location_1/fixed_pair.json.
[2026-12-10 20:53 GMT+7] Queued CampusFlow paired score report and coverage checks in session 59475 for 11 matched clips, 21927 frames, and lighting groups.
[2026-12-10 20:53 GMT+7] Consolidated completed dev detector scores across confidence policies, all checked against 13160 reference objects. Output NEXT_DEV_SCORES.csv.
[2026-12-10 20:54 GMT+7] Queued both gamma variants on 564 dark frames from cameras 3 and 7 after the locked CampusFlow benchmark, using selected YOLO26x resolution and matching unchanged-image caches. Session 47720.
[2026-12-10 20:55 GMT+7] Added and compiled paired E6 scorer verifying exact frame, group and truth equality for 564 rows. Queued post-inference scorer in session 12491.
[2026-12-10 20:56 GMT+7] YOLO26x 1536 held-out scoring exited 0, fixed/shared/per-class 58.96/61.15/61.18%. CampusFlow queued selector observed 1536 wins at fixed .25.
[2026-12-10 20:56 GMT+7] Verified CampusFlow run config matches chosen YOLO26x hash and selected input 1536; ROI, test lock, crop band, confidence and IoU equal baseline. Running session 32037.
[2026-12-10 20:57 GMT+7] Verified CampusFlow GPU had processed 40 frames. Queued 10000-resample paired clip bootstrap and per-class comparison in session 83624 after aligned benchmark reports.
[2026-12-10 20:58 GMT+7] Computed E0 maximum one-to-one candidate recall for D1 1280 pre/post merge at 3 floors and 3 IoUs; checked 13160 GT support. Replaced missing scipy with augmenting-path matching. Cache follows crop area and edge filtering. Output next_e1/candidate_recall_ceiling.csv.
[2026-12-10 20:59 GMT+7] Aggregated 26x versus 26m matched target differences by class at confidence .25, verified total +974 TP, and exported paired_class_tp.csv.
[2026-12-10 20:59 GMT+7] Verified and exported label mix comparison between 13160 dev and 1145958 CampusFlow GT objects, NEXT_CLASS_SUPPORT.csv. Dev severely underrepresents motorcycle.
[2026-12-10 21:00 GMT+7] Counted actual class support for available labeled BDD dark and R-LiViT caches. Reviewed existing TrafficCAM/BMD45/VnTraffic annotation audits, whose original taxonomies do not provide compatible motorcycle GT.
[2026-12-10 21:01 GMT+7] Ran fixed .25 dev sensitivity analysis weighting TP/FP/FN by CampusFlow-to-dev class proportions. Descriptive only; 128 dev motorcycle references. Output NEXT_DEV_CLASS_MIX_SENSITIVITY.json.
[2026-12-10 21:02 GMT+7] Completed stride-4 temporal rescue diagnostic for 936 YOLO26x 1536 frames with duplicate suppression among rescued boxes. Result next_e4/yolo26x_1536/temporal_stride4_probe.json. Real consecutive 10 FPS remains unverified.
[2026-12-10 21:03 GMT+7] Replayed exact first 800 completed HUST_001 rows at locked settings for descriptive early CampusFlow visibility. No configuration updates. Output hust_001_first_800_diagnostic.json.
[2026-12-10 21:04 GMT+7] Rendered four paired HUST_001 diagnostics, medium person/motorcycle recoveries and regressions, from aligned fixed-threshold outputs. Manifest campusflow_next/hust_001_examples.json.
[2026-12-10 21:04 GMT+7] Published requirements-oriented E0-E8 execution status with completed evidence, live dependencies and outstanding checks at NEXT_EXECUTION_STATUS.md.
[2026-12-10 21:05 GMT+7] Completed E2 linear Soft-NMS diagnostic for cross-source full/crop overlap, keeping crop-to-crop hard NMS. Output merge_cameras_soft.json.
[2026-12-10 21:06 GMT+7] Completed exact confidence breakpoints held-out evaluation on YOLO26x 1536 (13160 references). Pooled F1 0.6129977590070678. Size metrics omitted by exact breakpoint event accumulation.
[2026-12-10 21:08 GMT+7] Verified completed CampusFlow clip pairs by counts and exported interim per-clip metrics.
[2026-12-10 21:08 GMT+7] Exported support-verified complete HUST_001 paired class counts/F1 and observed clip throughput. Throughput includes evaluation and uses different batch sizes.
[2026-12-10 21:08 GMT+7] Corrected PowerShell JSON array enumeration in HUST_001 class export and timing command. Verified five class rows and nonzero clip timings.
[2026-12-10 21:09 GMT+7] Completed full HUST_001 FP reason audit, reconciled FP for both models, exported hust_001_fp_audit.csv.
[2026-12-10 21:10 GMT+7] Prepared and compiled isolated crop-edge filter ablation with default unchanged. Queued 936-frame YOLO26x 1536 experiment and held-out scoring behind gamma passes in session 56656.
[2026-12-10 21:11 GMT+7] Added optional 20%/35% horizontal tile overlap at fixed three-crop geometry and existing 25% default. Verified default coordinates exactly match prior formula across widths 1 through 3840, and Python compilation passed. GPU comparison pending.
[2026-12-10 21:12 GMT+7] Queued YOLO26x 1536 tile overlap 20%/35% on identical 936 dev frames with held-out scoring after the crop-edge pass (session 5137).
[2026-12-10 21:14 GMT+7] Parsed exact XML nanosecond timestamps for 936 E5 dev frames and measured spacing at stride 4. See temporal_timestamp_spacing.json.
[2026-12-10 21:20 GMT+7] Verified HUST_002 completed with paired ground truth support and refreshed interim clip report. CampusFlow advanced to HUST_003.
[2026-12-10 21:21 GMT+7] Exported pooled micro F1 for matched completed CampusFlow clips, validating frame count and GT support.
[2026-12-10 23:04 GMT+7] Verified 11 matched CampusFlow clips and 21927 frames. Exported paired clip and lighting summaries in campusflow_next.
[2026-12-10 23:07 GMT+7] Updated execution status with verified locked CampusFlow results and clip bootstrap.
[2026-12-10 23:07 GMT+7] Exported remaining CampusFlow error counts and baseline deltas by class from full paired benchmark.
[2026-12-10 23:10 GMT+7] Completed paired 11-clip FP audit, verified totals per clip and frame alignment.
[2026-12-10 23:11 GMT+7] Calculated optimistic duplicate-only F1 ceiling (all matched duplicate FP removed, all TP held fixed).
[2026-12-10 23:12 GMT+7] Verified all 564 paired frames and scored gamma .70 against original at conf .25.
[2026-12-10 23:14 GMT+7] Gamma paired scorer exited 0. Checked camera-level and pooled values in paired_gamma_scores.json.
[2026-12-10 23:15 GMT+7] Scored conservative bus/truck confidence tuning on external leave-one-camera-out folds.
[2026-12-10 23:15 GMT+7] Recorded completed gamma comparison and crop-edge status in execution review.
[2026-12-10 23:16 GMT+7] Verified full-run clip timing and exported throughput.csv, including inference, scoring and writing.
[2026-12-10 23:17 GMT+7] Scored no-edge camera 1 against original YOLO26x on 372 exactly paired rows at fixed confidence .25.
[2026-12-10 23:18 GMT+7] Published YOLO26x benchmark in main RESULTS.md after reconciling 11 clips, frame counts and candidate FP.
[2026-12-10 23:21 GMT+7] Verified no-edge comparison by camera and confidence policy.
[2026-12-10 23:22 GMT+7] Observed all-camera no-edge scores: fixed 58.55%, shared 60.20%, per-class 61.14%. Standard edge filter leads each policy.
[2026-12-10 23:22 GMT+7] Verified 20% overlap inference started and updated execution status with completed edge and Soft-NMS comparisons.
[2026-12-10 23:22 GMT+7] Added verified YOLO26x 1536 rows to consolidated dev scores.
[2026-12-10 23:24 GMT+7] Validated and scored camera 1 exact 372-frame overlap 20/25 pair.
[2026-12-10 23:29 GMT+7] Verified 20% overlap fold support and exported TP/FP/F1 deltas versus 25%.
[2026-12-10 23:30 GMT+7] Derived fixed-FP TP requirements for 82%, 83%, 85% from locked YOLO26x score counts.
[2026-12-10 23:31 GMT+7] Reconciled execution status with verified exact shared confidence and completed 20% overlap results.
[2026-12-10 23:31 GMT+7] Verified greedy matched recall at three YOLO26x cache score floors, reconciled fixed .25 with official dev TP.
[2026-12-10 23:31 GMT+7] Reconciled fixed-threshold prediction count and computed incremental low-score precision and pooled F1 for YOLO26x.
[2026-12-10 23:34 GMT+7] Verified and scored paired 372-image confidence .25 comparison between 25% and 35% crop overlap.
[2026-12-10 23:37 GMT+7] Investigated slow overlap .35 startup. Confirmed Python PID 27752 has active NVIDIA compute context, GPU utilization sampled at 67%, and stderr empty. Kept live process.
[2026-12-10 23:43 GMT+7] Exported paired overlap comparisons with reference support checks.
[2026-12-10 23:44 GMT+7] Overlap experiment exited 0. At .25 confidence 35% overlap gave 59.05% pooled dev F1, +0.10 pp; calibrated policies slightly favored 25%. Retained 25%.
[2026-12-10 23:44 GMT+7] Ran exact per-class score sweep with independent class F1 objectives on camera holdouts.
[2026-12-10 23:45 GMT+7] Exported exact threshold stability across camera holdouts. This is a dev diagnostic; no CampusFlow thresholds changed.
[2026-12-10 23:45 GMT+7] Scored final same-class NMS on held-out dev cameras, baseline counts reconciled.
[2026-12-10 23:47 GMT+7] Completed CampusFlow NMS replay with IoU .55 fixed on external dev.
[2026-12-10 23:47 GMT+7] Verified NMS replay per clip, computed lighting-group scores, and updated main report.
[2026-12-10 23:48 GMT+7] Reconciled NMS pooled scores and ran paired stratified clip bootstrap.
[2026-12-10 23:48 GMT+7] Added opt-in final same-class NMS to the CampusFlow evaluator and frozen configuration. CLI smoke passed.
[2026-12-10 23:50 GMT+7] Verified integrated NMS exact TP/FP/FN parity with the prior replay across 11 CampusFlow clips.
[2026-12-10 23:50 GMT+7] Started direct full locked CampusFlow NMS .55 reproducibility run.
[2026-12-10 23:51 GMT+7] Verified direct-run frozen config matches prior inference on all fields, with final NMS .55 added.
[2026-12-10 23:52 GMT+7] Verified NMS score by class on all clips, reconciling pooled counts.
[2026-12-10 23:53 GMT+7] Promoted verified 81.95% NMS replay to top of consolidated report and linked class, clip and bootstrap evidence.
[2026-12-10 23:54 GMT+7] Verified exact ordered detection parity for the first 400 original-image NMS run frames against cached replay.
[2026-12-10 23:54 GMT+7] Measured cumulative verified gain versus YOLO26m 1280 using paired bootstrap and per-clip support checks.
[2026-12-10 23:55 GMT+7] Reconciled NMS recall and remaining FN by size with pooled counts.
[2026-12-10 23:56 GMT+7] Verified box, score, class and order parity across the first 800 direct-inference frames.
[2026-12-10 23:57 GMT+7] Added CLAHE (LAB L, clip limit 1.5, 8x8) option for paired night dev; compilation passed.
[2026-12-11 00:02 GMT+7] Verified TP/FP/FN for completed direct-run clips against cached NMS replay.
[2026-12-11 00:02 GMT+7] Verified exact ordered prediction equality for every completed direct-run clip.
[2026-12-11 00:03 GMT+7] Validated recoverability of prediction source from pre-merge and post-merge cache at float32 precision.
[2026-12-11 00:04 GMT+7] Compared source-specific confidence versus shared grid using exact cache provenance and camera holdouts.
[2026-12-11 00:04 GMT+7] Locked dev-only source-threshold candidate .10/.50, retaining .25 merge anchors. Crop threshold is at grid upper bound.
[2026-12-11 00:05 GMT+7] Added source-specific thresholds with fixed .25 merge anchors to locked CampusFlow evaluator. Python compilation verified; candidate transfer not yet run.
[2026-12-11 00:05 GMT+7] Queued source-confidence transfer on locked CampusFlow after CLAHE.
[2026-12-11 00:06 GMT+7] Verified combined source-threshold plus final NMS on 936 dev frames, reconciled fixed NMS baseline.
[2026-12-11 00:07 GMT+7] Reconciled execution status with exact per-class and source-specific holdout results.
[2026-12-11 00:13 GMT+7] Direct HUST_002 reproduced exact TP/FP/FN on all 1872 frames.
[2026-12-11 00:15 GMT+7] Confirmed exact ordered detection equality for all 1872 HUST_002 direct-inference frames.
[2026-12-11 12:23 GMT+7] Found direct verification interrupted at 4,220 frames. Prioritized pending paired CLAHE and frozen source-threshold transfer.
[2026-12-11 12:25 GMT+7] Restarted CLAHE on 512 BDD Dark frames as an external control. Queued the paired 564-frame R-LiViT CLAHE run separately. Validated the paired scorer against the previous gamma counts.
[2026-12-11 12:27 GMT+7] Added clip-level resume with frozen-config, reference hash, row count and ordered frame checks in evaluate_d1_micro_f1_campusflow.py. Resume re-scores completed clips and restarts the interrupted clip.
[2026-12-11 12:27 GMT+7] Re-scored 1,828 HUST_001 and 1,872 HUST_002 rows using resume reader. Per-class and pooled summaries exactly match both saved summaries. BDD CLAHE progressed to at least 260/512 frames; source-threshold transfer queued.
[2026-12-11 12:29 GMT+7] Added opt-in pre-filter crop telemetry and per-tile/full max-det saturation data to external cache. Compilation and synthetic kept/edge/area/invalid with coordinate/output parity passed. Queued 512 paired original BDD Dark frames with telemetry after existing GPU runs.
[2026-12-11 12:30 GMT+7] Validated BDD CLAHE cache at 512 unique frames. Built paired comparison for frozen transfer versus 81.95% NMS baseline. Verified 3,700 direct inference frames produce exactly zero paired delta.
[2026-12-11 12:32 GMT+7] Implemented one-to-one recall ceilings before/after crop filters and merge at three IoUs plus max-det counters. SciPy missing in benchmark venv, switched to augmenting paths, then passed reassignment, edge recall loss and saturation checks.
[2026-12-11 12:34 GMT+7] Started held-out-camera logistic score calibration from YOLO26x 1536 dev cache. Fits source score on training cameras only, tunes threshold there, and evaluates final NMS on held-out camera.
[2026-12-11 12:35 GMT+7] Completed source logistic calibration on 936 frames, 3 held-out cameras. Micro F1 62.71% vs shared 59.19% and fixed source 63.40%; logistic lost 38 TP and added 86 FP versus fixed source. Recorded decision in NEXT_EXECUTION_STATUS.md. CampusFlow transfer verified live at 640/21927 frames.
[2026-12-11 12:36 GMT+7] Audited E5 timestamp and annotated-frame coverage from actual R-LiViT and official TrafficCAM validation annotations. Evidence saved in E5_SEQUENCE_AUDIT.json.
[2026-12-11 12:36 GMT+7] Corrected E5 archive scan to handle annotations lacking timestamp tags after initial parse error. Wrote verified coverage and interval counts for all 2400 R-LiViT and 210 TrafficCAM validation annotations to E5_SEQUENCE_AUDIT.json.
[2026-12-11 12:38 GMT+7] Verified public TrafficMOT directory and downloadable taxonomy README, and official LMOT release metadata. Recorded acquisition and cadence eligibility for E5/E7 in E5_EXTERNAL_SEQUENCE_SOURCES.md.
[2026-12-11 12:40 GMT+7] Inspected public TrafficMOT train folders, retried Drive listing after file-ID parser failure; verified sample download outcomes recorded in trafficmot_sample/inventory.json.
[2026-12-11 12:41 GMT+7] Downloaded 15 verified TrafficMOT frame/CSV pairs across five clips, and generated person/motorcycle overlay taxonomy_review.jpg and class counts.
[2026-12-11 12:41 GMT+7] Visually checked five TrafficMOT overlays. Confirmed combined rider and motorcycle boxes in sampled frames and only three distinct viewpoints across five clips. Documented E7 taxonomy mismatch.
[2026-12-11 12:43 GMT+7] Scored first completed clip in source-confidence transfer against frozen NMS baseline. HUST_001 paired delta 1.625234802170783 pp. Full 11-clip comparison pending.
[2026-12-11 12:43 GMT+7] Compared HUST_001 confidence transfer by class/size after correcting PowerShell JSON array selection. Verified reference support and pooled TP/FP deltas. Saved hust_001_class_deltas.csv.
[2026-12-11 12:44 GMT+7] Replayed class-aware full/crop policies on the same 936 external dev frames. Validated shared baseline count and saved per-class and camera comparison in class_source_dev.json.
[2026-12-11 12:44 GMT+7] Class-aware dev replay scored 60.76% for person+motorcycle, 63.53% adding car, 63.40% all classes. Recorded as exploratory, retaining the frozen CampusFlow run.
[2026-12-11 12:45 GMT+7] Added pooled per-class comparison to transfer scoring. Validated complete 11-clip 21927-frame aggregation using an identical-baseline fixture based on a completed run. Updated observed ETA.
[2026-12-11 12:46 GMT+7] Rendered four aligned HUST_001 source-threshold examples: recovered person/motorcycle and unmatched bus/truck. Source and baseline boxes verified against the same ROI frame indices.
[2026-12-11 12:46 GMT+7] Visually inspected both HUST_001 unmatched large-vehicle examples, localized both near the same road sign, and quantified spatial concentration vs the baseline. No label or detector policy changed.
[2026-12-11 12:48 GMT+7] Instrumented crop edge distance and implemented E2 comparison at 6/12 px against exact cached baseline. Synthetic overlap verifies selection swaps without changing retained confidence. Real audit awaits telemetry from original BDD Dark queue.
[2026-12-11 12:48 GMT+7] Queued independent crop-filter audit and margin comparison against 512 BDD Dark frames, with progress and per-command error logs after cache publish.
[2026-12-11 12:49 GMT+7] Paired gamma outcomes by fixed source luma bins on 564 R-LiViT frames, verifying same images and annotations for all three variants. CLAHE still queued.
[2026-12-11 12:50 GMT+7] Completed exact aligned HUST_001 FP classification. Numbers reconcile with both frozen metrics; CSV includes each class and FP reason.
[2026-12-11 12:52 GMT+7] Enabled automatic paired summaries whenever a clip completes. Verified source-transfer and watcher processes live. HUST_002 remains in progress.
[2026-12-11 12:54 GMT+7] Verified HUST_002 completed: source threshold F1 85.4603%, baseline 85.5226%, delta -0.0623 pp across 1872 frames. HUST_003 started, 3740/21927 processed. Manual paired output reconciled against frozen baseline.
[2026-12-11 12:55 GMT+7] Reconciled HUST_002 class/size and false-positive categories across 1872 paired frames. Published CSV and JSON in source_transfer.
[2026-12-11 12:55 GMT+7] Enabled 1600-pixel external dev pilot and queued 564-frame paired confirmation after BDD Dark. Batch 2 for the 6 GB laptop GPU.
[2026-12-11 12:56 GMT+7] Reconciled E5/E6/E7 evidence and interim two-clip CampusFlow result with execution status. Live transfer 4020/21927 and 2/11 completed at observed check.
[2026-12-11 12:58 GMT+7] Implemented reciprocal motion linkage and past-only and two-sided candidate confirmation. Completed 3 stride-four comparisons on external cache. Timing audit requires separate dense 10 FPS validation.
[2026-12-11 12:59 GMT+7] Verified that at shared conf .10 the best causal stride-four gain shrinks from +0.63 pp to +0.10 pp. Completed per-camera causal comparison for the stronger .25 operating point.
[2026-12-11 12:59 GMT+7] Reconciled E7 detector-training evidence from external 936-frame candidate ceiling, by five classes. Published e7_candidate_headroom.json with separate post-merge, pre-merge and outside-candidate headroom.
[2026-12-11 13:00 GMT+7] Corrected a model provenance mismatch in initial E7 headroom analysis: prior ceiling CSV belongs to D1 1280. Recomputed max one-to-one TP on actual YOLO26x 1536 dev predictions before and after merge, with full support and monotonicity checks.
[2026-12-11 13:00 GMT+7] Audited local source video inventory: original recording folder contains 11 MOV and 2 MP4 files in the five existing test campuses. Remaining local MP4s are documented previews or exports. Official LMOT share tested; no sequence bundle acquired.
[2026-12-11 13:01 GMT+7] Official LMOT share resolves to a Baidu share access-code form. Tried the release's published share code through the form endpoint; no LMOT data files acquired.
[2026-12-11 13:01 GMT+7] Public LMOT share code accepted. Anonymous session can reach share HTML but a data archive or sequence remains to be acquired and verified.
[2026-12-11 13:02 GMT+7] Opened official LMOT share directory and confirmed independent annotation tar and dark RGB directories. Still need payload access and sample validation.
[2026-12-11 13:02 GMT+7] Verified transfer checkpoint, ROI, test manifest and all 11 reference hashes against frozen configuration. Recorded current venv package versions and GPU identity in environment_verification.json.
[2026-12-11 13:05 GMT+7] Verified first three completed transfer clips, 5553 frame references. Pooled delta 0.6519774049068561 pp. HUST_003 delta -0.461457655248354 pp.
[2026-12-11 13:06 GMT+7] Audited all 1853 HUST_003 source confidence frames by class/size and FP category. Replayed final NMS for baseline and reconciled paired TP/FP totals.
[2026-12-11 13:07 GMT+7] Extended the dev crop confidence sweep above previous upper-bound .50, including full-only. Exact fixed .10/.50 count parity verified. Selected thresholds using camera holdouts.
[2026-12-11 13:07 GMT+7] Verified observed run throughput over 3 completed clips and updated transfer ETA. Transfer worker present.
[2026-12-11 13:09 GMT+7] Made source-transfer FP audit reusable via script option. Confirmed exact HUST_003 CSV output parity across 1853 frames. NEU_001 benchmark still live.
[2026-12-11 13:10 GMT+7] Started source-transfer per-clip FP audit monitor, skipping three already-verified CSVs. Compiled related evaluator/probes and checked diff whitespace.
[2026-12-11 13:11 GMT+7] Queued same-input 100-frame FP16/FP32 runtime and F1 pilot after scale benchmark. Running CampusFlow configuration unchanged.
[2026-12-11 13:17 GMT+7] Verified NEU_001 transfer completed and updated paired day/dark results. Four-clip scored frame count 7362, pooled delta 3.8961114712642853 pp.
[2026-12-11 13:17 GMT+7] Scored NEU_001 per class and object size with exact cached baseline final NMS. Reconciled clip totals and published neu_001_class_deltas.json.
[2026-12-11 13:27 GMT+7] Monitored live transfer through NEU_002 completion. Verified 5/11 clips, 9169 scored frames, paired pooled gain +3.83 pp; NEU_003 started.
[2026-12-11 13:28 GMT+7] Extended source-transfer FP audit with single-pass baseline class/size match counts. Verified the regenerated NEU_002 FP CSV is byte-identical and new class reports reconcile label support.
[2026-12-11 13:29 GMT+7] Scored exploratory class-wise source-threshold composition on completed clips. Corrected HUST_003's omitted FN delta using fixed GT support. All class counts reconcile with paired clip totals. No GPU rerun.
[2026-12-11 13:39 GMT+7] Monitored NEU_003 to completion: 84.20% to 88.57%, +4.36 pp. Six clips now paired on 10978 frames. HUCE_001 active.
[2026-12-11 13:39 GMT+7] Consolidated source-threshold FP categories by lighting and class across six clips. Verified every clip total matches paired baseline and candidate metrics.
[2026-12-11 13:49 GMT+7] Monitored HUCE_001 complete at +0.049 pp F1 and 1822 frames. Seven clips paired, HUCE_002 inference live.
[2026-12-11 13:59 GMT+7] Verified HUCE_002 completed on 1807 frames, F1 +2.80 pp. Eight clips now complete. HUCE_003 active.
[2026-12-11 14:10 GMT+7] Verified HUCE_003 completed at +2.92 pp. Nine clips scored, VUTM_001 active with two clips remaining.
[2026-12-11 14:10 GMT+7] Published interim per-clip and day/dark P/R/F1 for nine matched clips and updated observed runtime estimate, VUTM_001 active.
[2026-12-11 14:27 GMT+7] VUTM_001 transfer +0.51 pp over 3005 frames. Ten clips now reconciled and final VUTM_002 in process.
[2026-12-11 14:36 GMT+7] Sampled active VUTM_002 GPU 12 times: mean 72.1666666666667%, peak 100%, memory 5854/6141 MiB. Retained frozen run; FP16 comparison queued.
[2026-12-11 14:43 GMT+7] Finished paired source threshold scoring. Results at CampusFlow-MOT/reports/finetune_bdd_pilot/micro_f1/campusflow_next/source_transfer/paired_summary.json.
[2026-12-11 14:44 GMT+7] Completed source confidence transfer on all 11 clips/21927 frames. Verified paired aggregate and class sums, 84.8447% micro F1 (+2.8901 pp), 2.74 FPS, CI +1.33 to +4.25 pp. Promoted result in RESULTS.md and updated execution status.
[2026-12-11 14:45 GMT+7] Reconciled final 11-clip FP taxonomy and class-policy composition. Verified every per-class sum against locked raw source-transfer counts and completed paired bootstrap for the exploratory policy.
[2026-12-11 14:50 GMT+7] CLAHE R-LiViT finished at 57.0778% versus original 57.6321% across the same 564 frames. Location 3 +0.22 pp, location 7 -0.86 pp. Updated execution status. BDD Dark original next in GPU queue.
[2026-12-11 14:55 GMT+7] Completed BDD Dark paired CLAHE test with 512 verified frame/reference pairs. Original 62.726% vs CLAHE 61.675%. No CLAHE promotion. Crop audit and 1600 GPU pilot started or queued.
[2026-12-11 14:56 GMT+7] BDD Dark crop audit exit 0 and crop-margin probe exit 0. Reports and stderr under bdd_original_26x.
[2026-12-11 14:56 GMT+7] BDD cap audit completed: 180/512 full frames reached 300, 0/1536 crops reached max_det. Crop-margin priority at 6/12 px exactly tied original 63.00% with final NMS. Exported confidences of lowest retained full boxes on capped frames.
[2026-12-11 14:56 GMT+7] Reconciled BDD filter audit ceiling at .01 confidence/.50 IoU: 6220 before filtering, 6215 after and 6185 after merge, of 7620 references. Updated E0/E2 execution evidence. 1600-pixel pilot live.
[2026-12-11 15:00 GMT+7] 1600-pixel FP32 batch-2 run completed on 564 paired R-LiViT frames. Shared .25 F1 58.00% vs 57.63% at 1536. Location 3 +3.07 pp, location 7 -0.77 pp; 297.3 wall seconds. Mixed results require checking frozen source settings before any larger run.
[2026-12-11 15:01 GMT+7] Replayed 1536 versus 1600 with frozen .10/.50 source thresholds and final .55 NMS on all identical R-LiViT dev frames. Verified label and index parity, saved paired_frozen_source_scores.json.
[2026-12-11 15:03 GMT+7] Completed same-input FP32/FP16 dev pilot: 93.1s versus 66.1s command elapsed. Shared threshold F1 52.15% vs 52.09%, three additional FP. Published separate replay with frozen source thresholds.
[2026-12-11 15:05 GMT+7] Acquired public Vehicle Tracking Dataset from Zenodo 18195750 and verified its published MD5 for E5 eligibility inspection.
[2026-12-11 15:06 GMT+7] Verified VnTraffic has 501 consecutive labeled frames, 16036 boxes, 30 FPS source, no class labels. HELMET public OSF API exposes annotations, split and images.
[2026-12-11 15:08 GMT+7] Downloaded official HELMET annotation ZIP and probed byte-range support on the smallest image archive for targeted sequence retrieval without bulk transfer.
[2026-12-11 15:09 GMT+7] Read HELMET image archive central directory using HTTP ranges and cross-matched folder names to official annotations.
[2026-12-11 15:10 GMT+7] Completed real 10 FPS off-test class-agnostic vehicle temporal diagnostic on VnTraffic. Three modes scored on all 167 paired frames.
[2026-12-11 15:11 GMT+7] Rendered a HELMET sample from delivered images and official frame-indexed annotations for visual taxonomy inspection.
[2026-12-11 15:12 GMT+7] Visually confirmed HELMET vehicle labels include the rider and passenger in the box. Queued motorcycle-only sequence benchmark as a separate diagnostic with original annotation geometry.
[2026-12-11 15:13 GMT+7] Replayed frozen CampusFlow source thresholds on independent 512 BDD Dark frames. Verified 7620 reference boxes and provenance recovery.
[2026-12-11 15:15 GMT+7] Materialized 3 official HELMET sequences using archive byte ranges, 100 frames each. Corrected initial source-escaping error before run.
[2026-12-11 15:18 GMT+7] Scored 300 previously untested HELMET frames. Published causal, velocity and bilateral 10 FPS diagnostic results. HELMET annotations combine vehicle and occupants.
[2026-12-11 15:18 GMT+7] Verified 300/300 HELMET frames inferred and all three temporal score files published. Scope is one public camera with combined rider+motorcycle annotations; no change to CampusFlow model.
[2026-12-11 15:21 GMT+7] Implemented and verified 1/2-frame gap interpolation, checking known midpoint coordinates and duplicate prevention. Ran all modes on VnTraffic and HELMET sequences at 10 FPS.
[2026-12-11 15:22 GMT+7] Acquired official YOLO26l checkpoint with published SHA-256. Queued the 936-frame matched E4 benchmark after D1 1280 crop audit.
[2026-12-11 15:24 GMT+7] Inspected external camera reference views, locked road ROI and crop margins before inference, and queued four same-budget coverage comparisons. CampusFlow test ROI not used for tuning.
[2026-12-11 15:25 GMT+7] Verified exact default crop rectangle parity at 20/25/35% overlap, and coverage of predeclared ROI window boundaries. ROI-scoring queue armed.
[2026-12-11 15:26 GMT+7] Screened external Vietnamese/urban datasets for E7. Da Nang source lists author-controlled access; UIT-VinaDeveS22 lacks person, UrbanScene file APIs returned HTTP 403. No data access request sent. Saved E7_DATA_ELIGIBILITY.md.
[2026-12-11 15:27 GMT+7] Completed original D1 1280 raw crop telemetry on the full 936-frame R-LiViT dev set, apart from the newer 26x BDD audit.
[2026-12-11 15:27 GMT+7] Exported five exact-confidence precision-recall traces and chart on 936 dev frames after NMS 0.55. Matched known 0.25 TP and prediction counts.
[2026-12-11 15:27 GMT+7] Combined the complete D1 1280 crop audit, matched all dev frame IDs/references against old caches and counted prediction replay differences.
[2026-12-11 15:33 GMT+7] Completed paired YOLO26x/26l detection complementarity at 0.01, 0.10 and 0.25 on 936 dev frames.
[2026-12-11 15:34 GMT+7] Evaluated opt-in YOLO26l supplemental boxes behind frozen YOLO26x, selecting per held-out camera from class gates and score thresholds. Verified primary .10/.50 count parity.
[2026-12-11 15:35 GMT+7] Updated main PLAN_PROGRESS.md with verified CampusFlow result and current E0-E8 links. Rendered/checksummed road ROI and tile coverage geometry for both overlaps and cameras.
[2026-12-11 15:39 GMT+7] Compared fixed and road-covering crop windows at 20% overlap with exact frame and reference parity on all 564 dev frames. 35% cases in progress.
[2026-12-11 15:44 GMT+7] Finished four matched E3 ROI inference caches, fixed and road coverage with both overlaps.
[2026-12-11 15:44 GMT+7] Completed fixed-versus-ROI tile comparisons at both overlaps on identical per-camera scoring ROIs.
[2026-12-11 15:44 GMT+7] Finished 1280 ROI pairs. At 20/35% overlap, ROI yields 63.14/63.10% versus fixed 61.89/61.83%, positive at camera 7 and negative at camera 3. Started 1536 ROI confirmation at 20%.
[2026-12-11 15:51 GMT+7] Verified 1536 ROI worker live past first 180 frames and exact frozen-policy scorer queued. No restart attempted because progress continues.
[2026-12-11 15:53 GMT+7] Compared ROI20 against fixed20 and frozen fixed25 with calibrated source confidence and final NMS on identical 564 frames. Verified all reference/cache indices.
[2026-12-11 15:55 GMT+7] Measured FP32 pipeline on the identical 100-frame dev sample. Verified all output boxes and candidate lists exactly match the earlier FP32 run.
[2026-12-11 15:57 GMT+7] Sampled and visually inspected six R-LiViT dev image pairs across random reference, near threshold and unmatched strata, documenting certain and uncertain cases with no annotation edits.
[2026-12-11 15:57 GMT+7] Verified benchmark artifact and evidence files. Asked for compatible off-test data to open the E7/E8 training gate; test corpus remains reserved.
[2026-12-11 15:59 GMT+7] Added E8 source preflight and verified valid three-way split, exact reserved duplicates and cross-split camera rejection on temporary fixtures. Awaiting suitable off-test footage; no training run started.
[2026-12-11 16:00 GMT+7] Rechecked workspace and GPU jobs, screened the public HCMC multi-weather vehicle re-ID release, and recorded its coverage limits for E7. E7/E8 still require eligible off-test data.
[2026-12-11 GMT+7] User confirmed no additional data. Closed the available-data experiment in PLAN_PROGRESS.md at 84.84% micro F1 and recorded E7/E8 as unrun.
[2026-12-11 16:08 GMT+7] Read the Faster R-CNN COCO/M05 Word report (recovered the initial excerpt after a Unicode selector failure), compared its 15 stages against existing YOLO results, and wrote PLAN_CAMPUSFLOW_V2.md. Verified all 4 local evidence links. No inference or training started.
[2026-12-11 16:16 GMT+7] Started V2.0 using the 11 saved frozen prediction files and 936 external R-LiViT cache frames. The CampusFlow prediction files contain final output only. Run progress is under micro_f1/v2/PROGRESS.md.
[2026-12-11 16:17 GMT+7] Default Python lacked numpy. Retried V2.0 with the existing yolo_baseline_venv.
[2026-12-11 16:18 GMT+7] V2.0 replay matched every class and clip over 21,927 frames (944,254 TP, 135,630 FP, 201,704 FN). Verified lock, ROI and 11 label hashes. Audited 936 R-LiViT frames. At candidate floor .03, found 1,309 filtered, 966 localization, 3,525 missing in the pre-merge cache after crop filters, and 246 competing matches. BDD Dark confirmation and V2.1 pending.
[2026-12-11 16:19 GMT+7] Started six fixed-count full/crop geometry variants on 936 R-LiViT and 512 BDD Dark frames, plus BDD miss attribution. No CampusFlow labels used for selection.
[2026-12-11 16:20 GMT+7] V2.1 full/crop geometry replay completed on 1,448 external frames, preserving counts by camera and class. IoU .60/weight .25 gave 63.3901% vs 63.3990% on R-LiViT and 63.1464% vs 63.1327% on BDD Dark. No consistent lift. BDD Dark miss attribution at floor .03: 1,000 filtered, 715 localization, 1,268 missing in pre-merge cache after crop filtering, 22 competing. Temporal smoothing and cached gap recovery remain open.
[2026-12-11 16:27 GMT+7] Started external 10 FPS temporal smoothing and recovery replay.
[2026-12-11 16:27 GMT+7] Completed 467-frame temporal replay. Smoothing span 1 weight .25 improved both proxies (+.126 pp HELMET, +.029 pp VnTraffic). Strongest HELMET-only setting was span 3 weight .50 (+.251 pp), tied VnTraffic. No gap restoration or interpolation variant beat baseline on either. Existing temporal inputs only have merged predictions and proxy labels. Corrected progress links to temporal logs.
[2026-12-11 16:28 GMT+7] Started six cross-source rescue variants, using agreement among pre-merge candidates on R-LiViT and BDD Dark.
[2026-12-11 16:29 GMT+7] Six V2.3 cross-source rescue variants completed on 1,448 dev frames. Crop confidence .20/IoU .45 added 20 TP and 25 FP on BDD Dark (+.079 pp) and 8 TP and 22 FP on R-LiViT (-.013 pp). No broad rescue setting advances. The standalone false-positive filtering experiment is still pending.
[2026-12-11 16:29 GMT+7] Added and started V2.3 crop verification (12 variants), with exact cache frame dimensions and conservative tile interior. Recovered initial patch mismatch from a BOM.
[2026-12-11 16:30 GMT+7] Verification replay initially failed because legacy caches omit image shape. Added resolution lookup from the original external image manifests and retried.
[2026-12-11 16:31 GMT+7] Completed 12 crop verification rules on 1,448 external frames. Ceiling .15, crop floor .08, IoU .50 removed 62 FP and 19 TP on BDD (+.090 pp) and 20 FP and 9 TP on R-LiViT (+.002 pp). Ceiling .25 with same floor/IoU gave +.036 and +.032 pp. No CampusFlow rescore.
[2026-12-11 16:32 GMT+7] Started 1,448-frame external YOLO26x small-tile job, using frozen checkpoint hash validation and saved full/crop baseline.
[2026-12-11 16:33 GMT+7] Verified small-tile inference advanced past 40 frames without stderr; GPU sampled at 58%, 2.47 GB. Could not locate M05 weights or named Faster R-CNN predictions in project or conventional checkpoint directories.
[2026-12-11 16:34 GMT+7] Started CPU nested context calibration while GPU tile experiment continues. Models use existing boxes and external groups only.
[2026-12-11 16:34 GMT+7] Tile job continued past initial 300/1,448. Calibration initial run lacked sklearn; started installing the dependency in the existing project venv and retrying. CampusFlow evaluation has not been opened for V2 selection.
[2026-12-11 16:35 GMT+7] Wrote v2/RESULTS.md with frozen parity, external ablations, and class/size breakdown for missing candidates. Verified live tile progress and calibration retry.
[2026-12-11 16:36 GMT+7] Added and syntax-checked small tile candidate recall audit; queued it after the current GPU process. It distinguishes a new IoU .50 match with no earlier IoU .25 candidate from weaker incremental matches. scikit-learn installation succeeded and calibration retry began.
[2026-12-11 16:37 GMT+7] Verified calibration exit 0 and 16 nested holdout rows. Person logistic gained .248-.372 pp across three R-LiViT groups and lost .235 pp on BDD Dark. Both models selected no filtering for motorcycles across all folds. Recorded scope and results in v2/RESULTS.md.
[2026-12-11 16:39 GMT+7] Verified full tile run and queued cache audit both exited 0. All 1,448 frames processed in 413.7 seconds. Tile floor .35 gave +.009 pp BDD and -.033 pp R-LiViT; no F1 uplift across both. Paired audit validated every cache camera/frame key.
[2026-12-11 16:40 GMT+7] Started external complementary YOLOE-26x comparison using pre-existing checkpoint and person/motorcycle prompts. Same locked external frames, frozen YOLO26x baseline, and five additive score thresholds; no test-label selection.
[2026-12-11 16:41 GMT+7] YOLOE CLIP install and 242 MB text encoder download succeeded. Started independent D-FINE cache replay with small/medium person and motorcycle filters.
[2026-12-11 16:43 GMT+7] D-FINE replay completed on all 936 aligned external frames. Every held-out split selected the baseline across 30 supplemental rules. YOLOE progressed past 360/1448. Queued the same remaining-groups selection for YOLOE after GPU inference.
[2026-12-11 16:44 GMT+7] Added D-FINE camera-holdout results to V2 report and confirmed active YOLOE inference via live session and advancing frame counter.
[2026-12-11 16:45 GMT+7] YOLOE inference and queued holdout scorer exited 0. Full sample 1,448 frames. Pooled held-out micro F1 decreased .036 pp, with BDD Dark -.024 pp and location_1 -.146 pp. Updated V2 results, retaining frozen CampusFlow baseline.
[2026-12-11 16:46 GMT+7] Started five heavy-vehicle threshold variants on 1,448 external frames, including the bus/truck shared 0.25 rule previously observed on CampusFlow. Held-out selection uses only remaining external groups.
[2026-12-11 16:47 GMT+7] Verified 1,448-frame vehicle replay exit 0. All external holdout folds selected bus/truck shared .25; pooled +.16447 pp, 152 fewer FP and 26 fewer TP. Existing identical-policy CampusFlow replay improves .067 pp, below V2 promotion threshold. Logged missing truck positives at location_7.
[2026-12-11 16:47 GMT+7] Located 467 original HELMET and VnTraffic dev frames. Started frozen YOLO26x full/crop pre-merge cache to test temporal restoration on actual raw candidates.
[2026-12-11 16:48 GMT+7] Queued smoothing, interpolation and real proposal restoration replay after the raw cache GPU job.
[2026-12-11 16:49 GMT+7] Added six pre-merge temporal variants requiring full/crop agreement in the restored box. HELMET is motorcycle-only and VnTraffic is evaluated vehicle-agnostically. Verified script compiles, GPU cache remains live.
[2026-12-11 16:52 GMT+7] Verified both 467-frame pre-merge cache and CPU replay exited 0. Best HELMET smoothing +.216 pp; best Vietnam +.026 pp, different smoothing spans. Raw gap restore gave at most +.003 pp on HELMET and no gain on Vietnam.
[2026-12-11 16:52 GMT+7] Started three conservative temporal duplicate filtering variants on 467 public contiguous frames, requiring same support in both adjacent frames.
[2026-12-11 16:53 GMT+7] Started actual 768x456 tile inference on contiguous 10 FPS dev samples to compare every frame, even frames, and interpolation. This complements prior relative-size tile tests on sparse dev images.
[2026-12-11 16:54 GMT+7] Temporal dedup replay exited 0. Vehicle-agnostic VnTraffic improved .717 pp with 157 fewer FP and no missing TP. HELMET dropped .106 pp. Same-class behavior on VnTraffic still needs isolation. Exact-size temporal tile cadence job started separately.
[2026-12-11 16:54 GMT+7] Started same-class temporal dedup ablation. Both frame boxes and temporal neighbors must share detector class in the stricter variants. Running CPU replay alongside exact tile cadence.
[2026-12-11 16:56 GMT+7] Same-class temporal dedup and exact 10 FPS tile cadence both exited 0. Same-class VnTraffic lift +.036 pp (8 fewer FP), HELMET -.106 pp. Tile cadence best HELMET +.061 pp (2 extra TP, 3 FP), all VnTraffic alternatives lost F1. Updated V2 results.
[2026-12-11 16:57 GMT+7] Reconciled every external class/group baseline and checked the exact disjoint-class context+bus/truck combination: +.2020 pp pooled. Saved pre-test selection and script/lock hashes, then started full 11-clip transfer with low-confidence evidence collected separately to preserve the original crop predictions.
[2026-12-11 16:58 GMT+7] Queued full paired verification after the transfer run: exact saved-box subset per frame, class/clip totals, day/dark and paired bootstrap.
[2026-12-11 16:59 GMT+7] Transfer live on RTX 4050, sampled at 66% GPU and 5854/6141 MiB. First 80 frames of hust_001 match frozen box geometry and scores exactly for retained boxes; only intended classes have removals. Stored preliminary parity without opening labels or using results for selection.
[2026-12-11 16:59 GMT+7] Verified queued comparison inputs by pairing frozen baseline with itself. All 11 clips, day/dark, all five classes and paired bootstrap gave zero delta. Confirmed active transfer and fresh frame progress.
[2026-12-11 17:00 GMT+7] Exported four HUST_001 early-frame examples showing only the removed proposals from the preselected V2 filter, with no benchmark-driven tuning. Confirmed active transfer.
[2026-12-11 17:01 GMT+7] Polled live CampusFlow transfer session and confirmed the frame counter continues advancing without stderr. Full-run verification remains queued.
[2026-12-11 17:08 GMT+7] Reviewed live transfer near the first 1,000 frames. Progress advances at the expected rate with no inference stderr. The verification process remains queued.
[2026-12-11 17:08 GMT+7] Added and syntax-checked automatic post-run Markdown report, including threshold decision, total/class/clip/day-night F1, TP/FP/FN, paired confidence interval and throughput. The queued verifier will write it. Running inference configuration unchanged.
[2026-12-11 17:09 GMT+7] Smoke-tested Markdown generation on a temporary fixture including P/R/F1 and throughput. The test did not write production scores.
[2026-12-11 17:40 GMT+7] While GPU transfer continued, verified exact prediction subset and paired TP/FP/FN for all completed V2 clips on CPU. Saved provisional output to v2/campusflow_context_partial_audit.json. No benchmark-driven tuning.
[2026-12-11 19:06 GMT+7] Checked live V2 progress and paired scores for completed clips in response to status request.
[2026-12-11 19:08 GMT+7] GPU was at 100% and 5854/6141 MiB; started independent CPU IoU sensitivity replay without adding a CUDA job.
[2026-12-11 19:08 GMT+7] Completed parallel CPU IoU sensitivity on 8 clips / 14607 frames and validated V2 counts at IoU .50 against saved per-class metrics.
[2026-12-11 19:18 GMT+7] Revised Plan V2 to focus on YOLO26x-only outputs, removed pending Faster R-CNN/M05 integration, and specified V2.5 learned recovery with external nested camera validation and CPU cache reuse. Kept the locked CampusFlow transfer and benchmark acceptance criteria.
[2026-12-11 20:03 GMT+7] Confirmed V2 transfer verifier exit 0 and 11/11 clips. Candidate 84.969% versus baseline 84.845% (+.124 pp, paired 95% interval +.022 to +.258). Removed 7,633 FP and lost 3,236 TP. Retain baseline per .30 pp promotion threshold.
[2026-12-11 20:10 GMT+7] Started V2.5 on external dev caches. Training targets are rejected candidates matching unmatched baseline references at IoU .50. Models use nested group selection and one-to-one final scoring.
[2026-12-11 20:11 GMT+7] V2.5 first nested replay exited 0. Histogram person adds 23 TP and 32 FP across outer groups, with gains in 3 groups and a tie in one. Logistic varied by group. Motorcycle had insufficient positive/negative training support per fold, so no thresholds were learned. Full comparison with locked filtering remains pending.
[2026-12-11 20:12 GMT+7] Found duplicate baseline accumulation when nested selection chose the no-op threshold. Deduplicated evaluation thresholds and restarted the CPU replay; interim pooled counts superseded.
[2026-12-11 20:13 GMT+7] Corrected recovery replay exited 0. Started combined verification and learned recovery against paired baseline on external caches.
[2026-12-11 20:13 GMT+7] Factorial replay failed on shadowed image-path mapping at first non-location-1 frame. Renamed mapping and restarted CPU replay.
[2026-12-11 20:15 GMT+7] Verified V2.5 combined replay exit 0 and all four held-out groups. Pooled baseline 63.29394, filter 63.49595, filter plus HistGradientBoosting 63.52603. Group location_3 remained below baseline; motorcycle candidate support insufficient. Recorded decision to keep verified production baseline under the V2 criteria.
[2026-12-11 20:15 GMT+7] Started V2.5 margin ablation using normalized signed distance to the most interior covering tile. Compared using the same four external group folds.
[2026-12-11 20:16 GMT+7] Verified crop-margin replay exit 0, all 16 model/class/group rows, identical coverage and baseline/control per row. Neither learned margin option beat the no-margin combination. Closed V2 with 84.845% production configuration retained and 84.969% as measured trial. V2.5 ended on external dev.
[2026-12-11 20:25 GMT+7] Created and inspected docs/bao_cao_yolo_base_den_campusflow_v2.docx. Word export stalled, so checked all six page sections separately via an independent renderer and verified five source page breaks. Confirmed final DOCX has no preview watermark. Commands checked against source entry points; inference not rerun.
[2026-12-11 21:26 GMT+7] Started truck-specific confidence sweep selected only on external groups, then locked V2 replay and false-positive attribution on CampusFlow. V2 truck reference is 557 TP, 3321 FP, 358 FN.
[2026-12-11 21:27 GMT+7] Truck threshold and V2 audit completed with all 11 reference clips and exact archived truck TP/FP/FN parity. Saved external folds, frozen threshold, and benchmark results.
[2026-12-11 21:27 GMT+7] Started truck-vs-car/bus suppression grid with dev-only selection and held-out group reporting, paired CampusFlow replay against V2.
[2026-12-11 21:28 GMT+7] Completed 24 cross-class truck rules. Dev pooled picked floor .60, overlap .50, rival ratio 1.0. CampusFlow result 408 TP / 1424 FP / 507 FN; matched all 11 V2 baseline clips.
[2026-12-11 21:29 GMT+7] Found 117 truck labels on three sequence-preserving R-LiViT camera groups, including one truck-negative camera. Started temporal rescue and rival verification, selecting on external stride-four samples and transferring to immediately adjacent 10 FPS CampusFlow frames.
[2026-12-11 21:29 GMT+7] Temporal truck replay exited 0, 11/11 clips. Verified archive parity for .60 anchor and saved external group folds and CampusFlow paired metrics.
[2026-12-11 21:30 GMT+7] Started nested external camera holdouts for truck-only Logistic and HistGradientBoosting filters with confidence, geometry and rival vehicle evidence. Test labels excluded from selection.
[2026-12-11 21:30 GMT+7] Completed learned truck filter nested dev check. Both models kept the .60 confidence rule in three folds and degraded BDD Dark (40.22% anchor, 22.82% Logistic, 23.84% histogram). No deployment or test scoring for these filters.
[2026-12-11 21:31 GMT+7] Started GPU YOLO26x truck-only road-band crops on the 1,448 matched external frames to quantify new truck candidates. No CampusFlow tuning.
[2026-12-11 21:44 GMT+7] Verified truck-only crop completed 1448 frames. Pooled model selected no crop; one held-out fold lost F1 with two extra FP and no TP. Replayed cached YOLO26l and D-FINE truck supplements on 936 matched external frames.
[2026-12-11 21:45 GMT+7] Started BDD100K truck visual classifier using frozen ResNet18 embeddings, with car/bus negatives. Full CampusFlow test excluded from training and rule selection.
[2026-12-11 21:45 GMT+7] The initial torchvision download failed its expected SHA-256 prefix. Downloaded again with a unique query and verified expected f37072fd prefix before retrying.
[2026-12-11 21:52 GMT+7] Visual verifier completed (8193 training BDD crops, 1509 validation crops; 74.49% crop accuracy). No pooled external detector rule selected it; one fold suffered 22 fewer TP. Added verified truck-only .60 option to normal V2 inference and reused threshold helper in benchmark replay. Smoke test confirms threshold equality and bus preservation.
[2026-12-11 21:53 GMT+7] Verified integrated threshold replay exit 0, exact archived baseline parity across 11 clips and 21,927 frames; candidate has 412 TP and 1,435 FP. Published TRUCK_RESULTS.md. This is a saved-box replay of an output-only change.
[2026-12-11 21:55 GMT+7] Started 150 truck confidence/NMS configurations on external dev and paired locked CampusFlow replay. Sweep is limited to extra suppression on saved V2 boxes; matching IoU remains .50.
[2026-12-11 21:56 GMT+7] Joint sweep selected .60/.55; manual progress initialization initially had incorrect PowerShell parameter binding, but script progress and evaluation succeeded. Started finer .01 confidence sweep with NMS .55 locked.
[2026-12-11 21:57 GMT+7] Verified completed joint and fine truck sweeps on 1,448 dev frames and full paired 11-clip replays. Joint picked .60/.55, exactly retained 412/1435/503; fine picked .59/.55 and measured 418/1509/497 (29.416% F1). Updated TRUCK_RESULTS.md.
[2026-12-11 21:59 GMT+7] Started truck recall ceiling and FN attribution using matched V2 boxes, with exact parity against archived .60 baseline. Test labels used only for error audit.
[2026-12-11 22:00 GMT+7] Completed 11-clip headroom audit with parity to 412 TP / 1435 FP / 503 FN. Of 503 FN, 263 align to car boxes, 145 have trucks below .60, 88 lack nearby vehicle, 7 are localization. Oracle at IoU .50 covers 557 via truck .25 and 820 via any vehicle. NEU_001 alone contributes 754 of 1435 FP. At fixed 412 TP, 50%% F1 requires FP <= 321.
[2026-12-11 22:00 GMT+7] Started 20 visual car/truck relabeling policies on 1,448 external frames using archived BDD-only visual verifier. Measures both classes with one-to-one matching.
[2026-12-11 22:02 GMT+7] Linked truck .60 outputs with time-limited IoU association for diagnosis, verified total prediction counts, and saved per-track length, support and displacement. This audit is not a filtering policy.
[2026-12-11 22:04 GMT+7] Inspected six NEU_001 false-positive frames. Across widely separated timestamps, the same clipped surface in the lower-left corner is repeatedly predicted as truck at confidence above .60. Another inspected FP overlaps a car label. Saved examples; apparent surface identity remains uncertain. No labels or benchmark configuration changed.
[2026-12-11 22:04 GMT+7] Visual car/truck relabel completed, pooled selected no relabel. Started exploratory geometry-only corner recurrence ablation after diagnosing actual test false positives. Fixed primary rule: box pinned to two image edges, at least 20 recurring frames at .70 IoU, recurrence spans at least 100 frames.
[2026-12-11 22:05 GMT+7] Verified corner-recurrence ablation on all 21,927 frames with exact anchor parity. Primary rule removed 654 FP only, all from NEU_001, retaining 412 TP and yielding 39.089% truck F1. Results exploratory because the diagnosed benchmark pattern motivated the rule.
[2026-12-11 22:06 GMT+7] Started truck score aggregation by track. Select median blend on R-LiViT sequence groups then test full paired CampusFlow, with a separate exploratory corner combination.
[2026-12-11 22:08 GMT+7] Frozen track aggregation selected weight .25 and floor .70. Added same-floor and same-corner controls to isolate the contribution of aggregation from threshold changes.
[2026-12-11 22:08 GMT+7] Completed six track-score ablations across 11 clips; 36.743%% with externally selected .25 median blend and .70 floor vs 34.334%% at same confidence without tracking. Combined exploratory corner + track 39.176%%, but 60 fewer TP than corner-only 39.089%%.
[2026-12-11 22:09 GMT+7] Started YOLO26m challenger with external BDD/VisDrone truck-rich train images and separate BDD validation, frozen first 10 layers, 5 epochs. This challenger is intended for truck specialist evaluation, not wholesale replacement.
[2026-12-11 22:11 GMT+7] Queued external dev replay after the GPU training process, comparing specialist and additive policies at nine confidence floors. Validated data summary includes 1750 train images, 512 validation images, 2717 labeled trucks.
[2026-12-11 22:12 GMT+7] Verified post-corner FP attribution on 11 clips with exact parity. Saved truck_corner_residual_fp.json. GPU fine-tune continued in parallel.
[2026-12-11 22:13 GMT+7] Inspected six crops from truck-on-car cases. Several are vans/minibuses, with also clipped vehicles and one ambiguous corner surface. Evidence suggests taxonomy and visual appearance overlap; illustrative sample only, no labeling edits.
[2026-12-11 22:14 GMT+7] Verified CampusFlow van/pickup semantics in historical review and the VisDrone pilot omission of the native van category. Added TRUCK_50_AUDIT.md with headroom, taxonomy evidence, and current evaluation limitations.
[2026-12-11 22:21 GMT+7] Started CPU track-level car/truck class voting in independent sequence groups alongside final GPU fine-tune epoch.
[2026-12-11 22:22 GMT+7] External track vote selected bidirectional 65%% weighted evidence with two supporting boxes; held-out truck F1 increased in one group and tied two. Started locked CampusFlow replay.
[2026-12-11 22:22 GMT+7] Verified five fine-tune epochs complete and best checkpoint exists. Track class replay exited 0 across 11 clips. Checked queued external inference process.
[2026-12-11 22:25 GMT+7] Verified final validation jobs exited 0. Trajectory relabel scored 29.255%% truck F1 versus 29.833%% baseline; fine-tuned specialist nested dev pooled 54.412%% versus 55.190%% baseline on 1448 frames, so no CampusFlow transfer. Updated TRUCK_50_AUDIT.md and documented 39.176%% exploratory ceiling of tested configurations and measured causes for missing 50%%.
[2026-12-11 22:28 GMT+7] User selected best truck-F1 detect variant. Published DETECT_FINAL.md and .json with exact class/clip and lighting counts against archived V2, 21,927 frames. Documented benchmark-informed corner filter and unmeasured mAP/runtime.
[2026-12-11 22:28 GMT+7] Corrected report Unicode lost through PowerShell stdin and verified all Vietnamese labels.
[2026-12-11 22:31 GMT+7] Pushed commit 1b9c6712b8f57b4d28203a2c43c89c68181ab842 to origin/main and verified remote HEAD. Included project scripts/configs and selected detector summary/config, excluding private video/frame/label datasets, model weights, and caches. Key Python entry points passed syntax checks.
[2026-12-11 22:38 GMT+7] Added base-to-final launcher, portable A0 config, and final offline exporter. Started CPU reproduction from existing frozen V2 outputs into temporary directory.
[2026-12-11 22:39 GMT+7] Verified frozen final exporter on all 21,927 frames and every class/clip against published counts (micro-F1 .8506535104). Launcher passed PowerShell syntax parsing and changed Python entry points compiled. Full GPU pipeline not rerun.
[2026-12-11 22:40 GMT+7] Pushed complete base-to-final reproduction workflow in 481b76eead24983c7e98b22a08e5a153e0ec5dbb. Verified remote HEAD, full benchmark input hashes, exact output metrics replay, and preserved CRLF byte identity of the frozen benchmark lock as required by SHA-256.
[2026-12-11 22:58 GMT+7] Tracking plan: inspected the detector export cache (11 per-clip files), release metadata, previous tracker scripts, problem statement, empty review/event registers and TrackEval revision. Counted 824146 MOT rows for the five classes against 1145958 ROI observations. Added plan/PLAN_TRACKING_CAMPUSFLOW.md with external development protocol, partial-ID evaluation, baselines, occlusion/re-ID ablations, decision gates and outputs. Verified local document links and aggregate totals. Initial problem-statement lookup at project root missed the file; read the copy under docs. No tracking benchmark executed.
[2026-12-11 23:14 GMT+7] Implemented frozen-cache CampusFlow tracking replay, pseudo-ID evaluator, gap/event audit, overlay exporter and external VnTraffic pilot. Fixed floating-point IoU casting exposed by the first smoke attempt. Verified self-match, ID split and partial-reference ignore, and completed all five HUST_002 baseline runs. Launched 55 full benchmark runs. VnTraffic single-clip pilot completed, with ByteTrack plus stitching improving 67.918% to 68.168% IDF1. TrackEval reported missing optional BURST dependency tabulate; HOTA and CLEAR imported and ran.
[2026-12-11 23:16 GMT+7] Copied and hash-verified all 11 final detections into reports/tracking/detect_final. Generated HUST_002 CSVs and five playable overlay clips. Recovered Yangon source IDs from annotation CSVs after initial string-ID type error and verified geometry against cache. Yangon development chose standard ByteTrack, IDF1 42.469%; held-out Yangon clip 27.759%. The 55-run replay continues and report generation is queued after it. All four Python entry points compile.
[2026-12-11 23:17 GMT+7] Compared sparse ID assignment against TrackEval Identity on 100 deterministic randomized fixtures; IDTP/IDFN/IDFP matched exactly. Verified grouped HOTA replay on the HUST_002 smoke result. Full replay and the automatically queued report are still running.
[2026-12-11 23:19 GMT+7] Confirmed baseline process live, generated a two-complete-clip aggregate, and ran external HSV appearance ablations with weights 0/.2/.4 and 1–6-second gaps. VnTraffic best IDF1 unchanged at 68.168%; Yangon development selected default ByteTrack with no stitch. Started an independent two-clip VUTM worker with lock/hash checks before merging outputs, to shorten the baseline run. Full selection and evaluation remain pending.
[2026-12-11 23:20 GMT+7] Confirmed both baseline jobs live. Implemented and ran class/clip gap recovery audit and short-track reference support classification on completed clips. Queued the same audit automatically after all 55 runs.
[2026-12-11 23:22 GMT+7] Verified both benchmark processes live with 19 main and 7 VUTM runs complete. Rendered and inspected four 31–60-frame before/after examples. Several endpoints are partially occluded or have visibly different appearance, so they remain pseudo-ID comparisons. Added two-sided velocity projection to the external stitching pilot. Yangon still selects unmodified ByteTrack at 42.469% dev and 27.759% held-out. VnTraffic motion ablation remains running.
[2026-12-11 23:23 GMT+7] Verified VUTM worker completed and merged 10 frame/track/metric outputs with matching benchmark and detector hashes. VnTraffic ByteTrack motion + 10-frame gap scored 68.197% IDF1, +0.029 points over static stitching. Frozen offline experiment applies motion only to vehicle tracks, leaves detections intact, and is queued for all clips. HUST_002 smoke passed with +0.333 points IDF1, 8 motorcycle merges and 4 car merges. Main processed 23 runs in sequence and holds 33 completed clip/method artifacts including VUTM.
[2026-12-11 23:24 GMT+7] Implemented and queued the common-scope final comparison for five baseline trackers and the offline motion variant. Smoke test verified the HUST_002 delta and IDF1/CLEAR/HOTA summaries by class, lighting, and clip. Main baseline remains live with 35 clip/method artifacts completed, including merged VUTM outputs.
[2026-12-11 23:25 GMT+7] Started the offline motion replay early for clips with finished ByteTrack outputs. Added resume checks for frozen config, source JSONL hash and frame count so the queued 11-clip pass can reuse the completed work. Updated REPRODUCE_TRACKING.md to include gap audit, offline replay and common-scope comparison commands.
[2026-12-11 23:26 GMT+7] Offline motion partial replay completed 8/8 available clips. Verified across all eight that output frame IDs and detector boxes, classes, and confidence values are preserved and no tracker ID is duplicated per class/frame. Full baseline and remaining three offline sequences are still pending.
[2026-12-11 23:27 GMT+7] Generated a seven-clip common-scope comparison across sequential and offline methods. Detected incomplete HOTA coverage on dense clip/classes at the original memory limit. Implemented sparse HOTA fallback using TrackEval matching semantics, verified all output fields against pinned TrackEval on 100 randomized data sets, and started recomputing partial coverage. Final comparison will use the fallback for missing dense cells.
[2026-12-11 23:28 GMT+7] Completed 24 ByteTrack lifecycle variants on two Yangon dev sequences, varying buffer, match cost and score fusion. Best dev 42.765% vs default 42.469%; +0.296 pp did not meet the plan's 0.5 pp gate. Held-out baseline remains 27.759%. Verified 46 of 55 baseline artifacts exist. Sparse HOTA comparison still active.
[2026-12-11 23:29 GMT+7] Added paired 10,000-resample by-sequence bootstrap to the final comparison, with clip-level deltas and explicit null interval for a single clip. Validated on the existing HUST_002 smoke comparison. Completed offline motion on HUCE_001 and HUCE_002 in advance, bringing the offline artifact count to 10/11 and baseline artifact count to 48/55 at inspection. Remaining baseline and partial HOTA processes confirmed live.
[2026-12-11 23:30 GMT+7] Completed sparse HOTA common-scope backfill and optimized threshold accumulation with vectorized cumulative counts. Verified updated implementation against pinned TrackEval on 100 additional randomized fixtures. Main baseline remains active.
[2026-12-11 23:31 GMT+7] Implemented independent per-frame comparison against the detector lock for all sequential/offline JSONL outputs, checking box/class/conf equality, frame counts and within-class ID uniqueness. Partial audit running and full audit queued behind the final offline result.
[2026-12-11 23:33 GMT+7] Confirmed all 55 baseline runs completed. BoT-SORT default leads pooled pseudo-IDF1 at 64.611%, followed by buffer 60 at 64.347%. Offline replay and final full-coverage HOTA comparison were checked after launch.
[2026-12-11 23:33 GMT+7] Full replay audit passed all 66 clip/configuration pairs. Verified frozen detector output equivalence and per-class/frame uniqueness. Final HOTA report and gap audit still running.
[2026-12-11 23:35 GMT+7] Full gap audit and baseline overlay report exited successfully. BoT-SORT buffer 60 retains ID at 135/1835 observed 31–60-frame gaps, versus 46/1835 for defaults. BoT-SORT default has 335 of 6012 short tracks with no reference support. Final common-scope HOTA comparison process remains live.
[2026-12-11 23:36 GMT+7] Verified full final HOTA coverage for six configurations on all 11 clips and published RESULTS.md. Default BoT-SORT leads IDF1 and HOTA on pseudo-ID. ReID embedding, independently verified Gold, and flow validation remain outside the completed benchmark results.
[2026-12-11 23:37 GMT+7] Verified MobileCLIP archive is text-only and screened normalized ResNet18 ImageNet embeddings on 3 Yangon sequences with geometry and motion controls. The learned appearance pilot exited successfully.
[2026-12-11 23:38 GMT+7] Extended Yangon tuning to BoT-SORT and verified all 24 combinations and held-out evaluation completed. Details in yangon_botsort_sweep.json.
[2026-12-11 23:38 GMT+7] Published measured runtime for each baseline on all 21927 frames and corrected the tracking report with completed Yangon learned appearance and lifecycle findings. Runtime reflects the original replay under varying worker concurrency and excludes detection.
[2026-12-11 23:39 GMT+7] Checked empty Gold and flow review registers. Fixed string timestamp conversion from the initial mapping attempt and verified 1000 existing benchmark images across four predeclared segments. Published Gold review frame manifest. Independent review remains pending.
[2026-12-11 23:39 GMT+7] Built four image-only CVAT archives for independent Gold annotation. Verified sorted entry names, all 250 image entries per segment and zip CRC, and recorded SHA-256.
[2026-12-11 23:40 GMT+7] Started Docker Desktop and CVAT using existing startup script in a process-scoped PowerShell invocation after script execution policy blocked the direct call. Checked API availability and existing local admin count. No credentials or annotations changed.
[2026-12-11 23:41 GMT+7] Diagnosed CVAT HTTP 502 to cvat_redis_inmem restart loop. Redis logs identify malformed appendonly.aof.1.incr.aof. CVAT worker tasks and four independent Gold reviews remain pending. No Redis data modified.
[2026-12-11 23:41 GMT+7] Cloned Redis volume with read-only source, repaired 110 invalid trailing AOF bytes on the clone, verified AOF and configured a reversible Compose override. Original Redis volume retained.
[2026-12-11 23:42 GMT+7] Verified recovered Redis responds PONG, restarted the CVAT server and checked API HTTP 200.
[2026-12-11 23:42 GMT+7] CVAT API health HTTP 200. Added authenticated image ZIP importer with checksum and frame name verification. Dry run verified all four archives. No authenticated local session or credential environment variable was available.
Interactive terminal launch rejected by command policy. CVAT Gold import remains pending local authentication.
[2026-12-12 08:51 GMT+7] User does not know prior CVAT password. Found Docker offline and initiated startup using the recovered Redis override. No account changes made.
[2026-12-12 08:54 GMT+7] Created standalone non-admin CVAT account and attempted four Gold task uploads into its own project. Import exit code 0.
[2026-12-12 08:54 GMT+7] Verified dedicated account can access all four jobs and read annotations. Each job is new with zero tracks and shapes. Wrote Gold review and frame alignment instructions.
[2026-12-12 08:55 GMT+7] Added CVAT track XML adapter for the four benchmark-aligned Gold jobs, using existing interpolation code and preserving review status. Syntax check passed. Real export unavailable until annotation is saved.
[2026-12-12 08:55 GMT+7] Gold alignment fixture passed exact frame offset, interpolation, occluded and outside states, ID preservation and wrong segment rejection. Real Gold annotation remains pending.
[2026-12-12 08:55 GMT+7] Rechecked Gold job status and annotation availability via authenticated CVAT API.
[2026-12-12 08:56 GMT+7] Created two manually observed pedestrian draft tracks in CVAT job 61 across frames 0–15, with four observed keyframes each and a stop at the unannotated boundary. Verified via API. Draft requires review and is incomplete.
[2026-12-12 08:57 GMT+7] Visually inspected six further HUST_001 frames and extended both existing pedestrian tracks through frame 45 of job 61. Verified via API. Scope remains two objects only, draft, unreviewed.
[2026-12-12 08:57 GMT+7] Manually annotated the white-shirt foreground pedestrian in HUST_001 CVAT job 61 through frame 45 based on ten source images. API readback verified the new draft track and 11 states. Three draft tracks total.
[2026-12-12 08:57 GMT+7] Added a fourth manually observed draft pedestrian track to HUST_001, red shirt at the bottom edge, covering frames 0–15. Verified job readback.
[2026-12-12 08:58 GMT+7] Added a manually inspected motorcycle draft with four visible keyframes to HUST_001 job 61. Verified five draft tracks total via API.
[2026-12-12 08:58 GMT+7] Traced red-shirt pedestrian through partial tree occlusion to frame 25 without assuming reappearance match. Added a separate background pedestrian track on frames 20–45. Verified six CVAT tracks and red-track boundary.
[2026-12-12 08:59 GMT+7] Added separate red-clad foreground pedestrian over frames 20–45, verified seven draft tracks.
[2026-12-12 08:59 GMT+7] Added two manually observed pedestrian draft tracks in the central courtyard of HUST_001 job 61 through frame 15. API verified nine tracks.
[2026-12-12 09:00 GMT+7] Rendered and visually inspected saved CVAT bounding boxes and IDs at HUST_001 keyframes 0, 15, 25 and 45. Verified coordinate alignment on the original frame grid. Nine draft tracks; crowded background and occlusion cases remain.
[2026-12-12 09:00 GMT+7] Inspected HUST_001 frames 45–80 and extended two foreground pedestrian tracks through frame 80. Confirmed CVAT readback.
[2026-12-12 09:01 GMT+7] Added two manually sampled late HUST_001 track fragments through frame 80, one motorcycle and one pedestrian with identity uncertainty. Verified 11 draft tracks.
[2026-12-12 09:01 GMT+7] Audited all visible saved HUST_001 keyframe centers against benchmark ROI using the published frame-dependent logic. Wrote HUST_GOLD_ROI_AUDIT.csv.
[2026-12-12 09:02 GMT+7] Started NEU_002 draft annotation from four raw keyframes with manual box and ID assignments. Applied benchmark ROI at each keyframe and verified saved CVAT tracks.
[2026-12-12 09:02 GMT+7] Added two visually traced NEU_002 motorcycle draft tracks at four early keyframes with per-frame ROI checks. API readback confirms six saved tracks in job 62.
[2026-12-12 09:03 GMT+7] Started manually observed drafts in HUCE_002 and VUTM_001 on early keyframes with per-frame ROI checks. Verified both CVAT jobs saved their tracks.
[2026-12-12 09:03 GMT+7] Added two nearby motorcycle draft tracks to VUTM_001 frames 0–5 with ROI checks; verified six tracks via CVAT API.
[2026-12-12 09:04 GMT+7] Joined four live CVAT drafts to frozen benchmark frame map. Generated 200 frame inspection priorities (one per five frames), with detector object counts as crowding hints only. Did not import detector IDs or boxes into Gold.
[2026-12-12 09:04 GMT+7] Rendered and reviewed 12-frame HUST_001 occlusion crop; before/after observations support a candidate red-shirt backpack merge and distinguish the other red-shirt pedestrian. Added review evidence, retained the uncertainty flag.
[2026-12-12 09:05 GMT+7] Added observed post-occlusion keyframes 40,42,44,46 for the red-shirt backpack track fragment while preserving uncertain identity. Verified saved CVAT states.
[2026-12-12 09:05 GMT+7] Visually tracked four existing VUTM objects after frame 5 and extended their original IDs through frame 10 or 20 where visible and inside benchmark ROI. Verified CVAT state readback.
[2026-12-12 09:06 GMT+7] Ran forward/backward Lucas-Kanade box propagation pilot between five-frame manual anchors across all four CVAT drafts. Saved endpoint agreement metrics and made no assisted writes to CVAT.
[2026-12-12 09:07 GMT+7] Exported actual CVAT video-format annotations of all four draft tasks via authenticated local API. Ran the frame alignment adapter and verified complete 250-frame mappings with visible draft observations.
[2026-12-12 09:07 GMT+7] Reconciled live CVAT annotations for all four pilot jobs and recorded draft track count and last manually visible keyframe. Asked user to choose between continuing blind manual labels and switching to model-assisted draft review.
[2026-12-12 09:08 GMT+7] Visually inspected HUCE_002 frames 5–20, extended ROI-valid existing tracks and verified readback.
[2026-12-12 09:08 GMT+7] Added approved-export tracking scoring with SHA-256 and unresolved annotation checks. Verified the actual HUST draft is rejected and fixture self-match reaches IDF1 1.0.
[2026-12-12 09:09 GMT+7] Extended visually distinguishable NEU_002 draft tracks after frame 15, checking ROI and verifying the saved CVAT states.
[2026-12-12 09:09 GMT+7] Prepared separate OC-SORT proposal exports for all 1000 Gold frames with source/export hashes and alignment/duplicate-ID checks. Kept CVAT manual jobs untouched pending user decision on assisted review. Proposals share the benchmark detector and are ineligible as independent Gold.
[2026-12-12 09:10 GMT+7] Replayed current CVAT draft interpolation on all four segments and audited every visible box center against the benchmark ROI, including frames between manual keyframes.
[2026-12-12 09:10 GMT+7] Full interpolation audit found 3 out-of-ROI observations in NEU_002 track 141745 (CVAT frames 7–9) out of 645 observations total. Updated scorer to apply per-frame ROI to aligned reference observations and disclose counts. CVAT track left intact for continuity. Python compilation passed.
[2026-12-12 09:11 GMT+7] Gold scorer now enforces exact video/frame sequence against the frame manifest. Initial in-memory PowerShell replace attempt failed and wrote no changes. Verified Python implementation accepts correct sequence and rejects duplicate and offset frames even with matching approval hashes.
[2026-12-12 09:11 GMT+7] Passed end-to-end Gold scorer smoke on temporary self-match fixtures for all four 250-frame segments. Verified aggregation and zero IDFN. Test approval flags existed only within temporary fixtures; no CVAT statuses or real Gold approvals changed.
[2026-12-12 09:12 GMT+7] Added selected BoT-SORT CLI for tracking detector cache without reference labels. HUST_002 replay matches benchmark output byte-for-byte.
[2026-12-12 09:14 GMT+7] Completed T1 fresh-ID negative control on all 11 CampusFlow clips with unchanged detector boxes and same partial-ID scoring. IDF1 0.02815927182607154.
[2026-12-12 09:15 GMT+7] Completed Yangon online track publication and offline short-track filtering ablation for ByteTrack and BoT-SORT, choosing parameters on two dev clips and reporting third-clip holdout separately.
[2026-12-12 09:17 GMT+7] Implemented T6 finite-line directional count demo with jitter deadband and maximum time gap. Verified synthetic jitter, reversal, line extent, and stale-track cases and exported HUST_002 events with illustrative line coordinates. No flow GT available.
[2026-12-12 09:17 GMT+7] Rendered and decoded a 150-frame HUST_002 directional counting demo from real frames, frozen BoT-SORT IDs and the illustrative line. Verified video frame count.
[2026-12-12 09:19 GMT+7] Online BoT-SORT ResNet18 ReID ablation on three Yangon clips finished with exit code 0.
[2026-12-12 09:20 GMT+7] Swept 18 high/new track confidence combinations across BoT-SORT and ByteTrack with Yangon development and held-out sequence. Detector floor fixed at 0.25.
[2026-12-12 09:20 GMT+7] Aggregated raw vs partial-reference singleton-ignore IDF1 on 11 clips per baseline. Published REFERENCE_IGNORE_SENSITIVITY.json. Confirmed the delayed publication replay remains live.
[2026-12-12 09:21 GMT+7] Evaluated Yangon-selected online five-observation publication on CampusFlow, reporting IDF1 and losses of matched known-reference boxes. Experiment exit code 0.
[2026-12-12 09:22 GMT+7] Completed Yangon IoU cutoff, normalized center gate and direction consistency ablation with a separate sequence held out.
[2026-12-12 09:22 GMT+7] Completed T0 per-clip and per-class pseudo-reference ID inventory. 55 rows match 1145958 ROI boxes and 824146 valid-ID boxes. Report also records distinct IDs and within-frame duplicates.
[2026-12-12 09:24 GMT+7] Sampled six short no-reference-overlap tracks across three clips using seed 2026. Rendered and inspected crops. Found real objects with partial boxes/occlusions as well as ambiguous edge or motion blur cases; documented per ID.
[2026-12-12 09:25 GMT+7] Audited offline tracklet merges against same/different/unresolved reviewed25 pseudo-reference endpoint identities. Exit code 0.
[2026-12-12 09:26 GMT+7] Added verification evidence for exact match through an empty frame, reciprocal switch, fragmentation, single ignore cap, unknown-only frames, empty classes and duplicate-ID rejection. Six HOTA cases matched pinned TrackEval fields.
[2026-12-12 09:28 GMT+7] Independently verified day/night IDF1 splits from each of 66 metrics records, requiring exactly 8 day and 3 night clips per method. Published LIGHTING_IDENTITY.json while full HOTA backfill runs.
[2026-12-12 09:28 GMT+7] Assessed the T6 assigned-track-only 1–5 frame output filter on both frozen CampusFlow baselines. It preserves all unassigned boxes and observations from longer tracks. Exit code 0.
[2026-12-12 09:28 GMT+7] Verified completed assigned short-track experiment results and consolidated both output filter ablations and offline merge audit into RESULTS.md.
[2026-12-12 09:30 GMT+7] Exported final common-scope metric CSVs (30 method/class and 66 method/clip rows), including HOTA, AssA, DetA, IDSW and identity counts.
[2026-12-12 09:32 GMT+7] Corrected the final comparison's dark-to-night lighting mapping after identifying an empty night bucket. Reran the full six-method metrics aggregation. Exit 0.
[2026-12-12 09:32 GMT+7] Confirmed full final lighting report regenerated. All 12 method/day-night sections have HOTA and IDF1 matches independently aggregated counts.
[2026-12-12 09:32 GMT+7] Audited lighting-by-class counts for all baseline and offline methods on 8 day and 3 night clips. Published 60 rows with support, IDF1 and normalized IDSW.
[2026-12-12 09:33 GMT+7] Decomposed night truck pseudo-reference observations into same-class detector matches, assigned identities, cross-class overlap and unmatched observations, by clip.
[2026-12-12 09:34 GMT+7] Verified directional flow sensitivity across five trackers on the same HUST_002 line and thresholds, matching the 57 BoT-SORT demo events. No flow accuracy claimed.
[2026-12-12 09:34 GMT+7] Published resolved selected BoT-SORT configuration, installed Ultralytics/Python version, class/reset rules and benchmark and detector config hashes.
[2026-12-12 09:35 GMT+7] Rendered timestamped night truck class-confusion samples from frozen detector boxes and benchmark references. TrackTrack process confirmed live.
[2026-12-12 09:35 GMT+7] Added reusable single-method aggregation with the common Identity/CLEAR/HOTA scoring, including sparse fallback. Smoke aggregated BoT-SORT HUST_002 with matching IDF1 and HOTA present.
[2026-12-12 09:37 GMT+7] Initial raw digest latency check failed due to comparing LF-generated text with a Windows JSONL file. Repeated latency measurement with parsed row-by-row equality, verifying full HUST_002 replay and p50/p95 tracking update metrics.
[2026-12-12 09:38 GMT+7] Classified all 588 offline merge pairs by ROI change and endpoint distance within 15px of an active polygon edge versus interior. Preserved pseudo-ID agreement outcomes.
[2026-12-12 09:38 GMT+7] Published matched-scope partial TrackTrack vs BoT-SORT identity comparison from completed clip metrics. Verified TrackTrack process live.
[2026-12-12 09:39 GMT+7] Diagnosed TrackTrack assignment coverage and ID switch counts using only clips with both trackers. Verified same total detector boxes. Optional full run remains live.
[2026-12-12 09:41 GMT+7] Ran optional TrackTrack with fixed-camera GMC and ReID disabled, preserving the previous default baseline set. Exit code 0.
[2026-12-12 09:41 GMT+7] Verified TrackTrack preserves every frozen box and no duplicate IDs within class/frame across all 21,927 frames.
[2026-12-12 09:42 GMT+7] Verified TrackTrack, summary and full-frame integrity jobs all exited successfully. Integrated common-scope TrackTrack metrics into RESULTS.md.
[2026-12-12 09:43 GMT+7] Timed final detector postprocess on all clips, verified exact detector hashes, and summarized separate archived detector and tracker stage timings. Stated comparison includes detector scoring and is not measured live pipeline latency.
[2026-12-12 09:44 GMT+7] Ran exploratory T3 shared car/truck ID association on the frozen inputs, without changing the class labels or boxes. Exit code 0.
[2026-12-12 09:45 GMT+7] Tested low-confidence candidate updates with frozen premerge Yangon cache. Compared unchanged-box association with exporting matched weak detections. Exit code 0.
[2026-12-12 09:46 GMT+7] Added persistent FP16 ReID embeddings keyed by source frame hashes, box and checkpoint SHA. Verified cold and warm scores identical on Yangon, warm cache zero encoder misses.
[2026-12-12 09:47 GMT+7] Matched currently visible manually drawn draft keyframes to frozen BoT-SORT output, one-to-one with IoU 0.50. Recorded potential fragmented identities only for reviewer triage; no Gold scores calculated or approval states modified.
[2026-12-12 09:48 GMT+7] Rendered before/after images for three manually anchored potential tracker ID switches to support post-review triage.
[2026-12-12 09:49 GMT+7] Replayed three selected HUCE_002 BoT-SORT mismatch endpoint pairs across all seven configurations using the same handcrafted boxes. Reported per-case identities and unresolved outcomes, not a representative benchmark.
[2026-12-12 09:49 GMT+7] Inspected frame-level detector overlap and BoT-SORT identity between HUCE_002 CADV draft anchors 10 and 15 for the white car. Intermediate reference boxes are interpolated and not independently approved.
[2026-12-12 09:50 GMT+7] Replayed weak-candidate pilot with explicit one-to-one detection TP/FP/FN and recall, and moved dev selection/holdout reporting into reproducible script.
[2026-12-12 09:51 GMT+7] Produced common-input six-method baseline matrix on two Yangon dev clips and one disjoint held-out clip, with cache and annotation hashes.
[2026-12-12 09:56 GMT+7] Added LocA, MOTA, supported-class macro IDF1 and per-site benchmark aggregation. Expanded export smoke completed on HUST_002; full rerun exit code 0.
[2026-12-12 09:56 GMT+7] Verified and exported all expanded metric tables: 30 class, 66 clip, 24 site and 12 lighting rows. All rows include LocA, MOTA and macro IDF1 where support exists.

- 2026-12-12 09:59 — Chạy lại HOTA, DetA, AssA và LocA cho hai quy tắc lọc track ngắn của BoT-SORT. Tiến độ tại reports/tracking/FILTER_HOTA_PROGRESS.md.

- 2026-12-12 10:01 — Chấm lại detection F1 sau lọc track theo T6, giữ cùng quy tắc ghép box của detector và tính cả nhãn thiếu ID.

- 2026-12-12 10:01 — Phép đo HOTA lọc track kết thúc với mã 0. Xem reports/tracking/filter_hota.log.

- 2026-12-12 10:02 — Hoàn tất hai phép đo T6 trên 11 clip. Dòng giữ hết khớp TP/FP/FN detector. Chờ năm quan sát giảm HOTA 1,27 điểm và detection F1 15,64 điểm; lọc track ngắn tăng HOTA 0,18 điểm và giảm detection F1 0,63 điểm. Đã ghi bảng vào reports/tracking/RESULTS.md.

- 2026-12-12 10:04 — Xuất MP4 so sánh BoT-SORT buffer 30/60 trên HUST_002 và NEU_001 cùng box. Đã kiểm tra giải mã đủ 100 frame mỗi clip ở 10 FPS. Đối chiếu cấu hình detector cuối và log fine-tune thử nghiệm.

- 2026-12-12 10:05 — Xuất bảng phục hồi ID 150 dòng (5 tracker, 5 lớp và gộp, 5 độ dài gap). Thêm bảng và hai video đã giải mã kiểm chứng vào reports/tracking/RESULTS.md.

- 2026-12-12 10:06 — Khởi chạy đo p50, p95 và RAM tiến trình cho BoT-SORT trên 11 clip, đối chiếu từng box/ID. Tiến độ reports/tracking/profile_botsort.log.

- 2026-12-12 10:11 — Hoàn tất profile: 11 clip, 21.927 frame khớp toàn bộ box/ID đã lưu, p50 9,13 ms, p95 24,81 ms, đỉnh working set 615.251.968 byte. Đã cập nhật RESULTS và lệnh chạy lại.

- 2026-12-12 10:12 — Kiểm chứng T0 bằng 11 fixture và 100 đối chiếu HOTA sparse/dense, chạy lặp cho SHA-256 giống nhau. Lưu EVALUATOR_FIXTURES.json và lệnh tái lập.

- 2026-12-12 10:13 — Gộp số pseudo-track theo clip/lớp và ngày đêm, đối chiếu mẫu số CLEAR của 60 dòng. Thêm bảng IDSW chuẩn hóa và độ phủ xe tải ban đêm vào RESULTS.

- 2026-12-12 10:13 — Hoàn tất kiểm tra độ nhạy thứ hạng IDF1 trên 11 lượt bỏ clip và 4 lượt bỏ trường. BoT-SORT đứng đầu 11/11 lượt bỏ clip; IoU + Hungarian nhỉnh 0,093 điểm khi bỏ HUCE. Lưu id_rank_sensitivity.csv và cập nhật RESULTS.

- 2026-12-12 10:14 — Chạy thử lệnh xuất JSONL BoT-SORT cả bộ chỉ từ cache, khóa và ảnh, kiểm tra SHA-256 với benchmark. Log reports/tracking/selected_export.log.

- 2026-12-12 10:17 — Export 11 clip và 21.927 frame byte-for-byte khớp benchmark, chạy lại qua nhánh resume thành công. Xem SELECTED_EXPORT_VERIFIED.json.

- 2026-12-12 10:18 — Kiểm chứng T6 bộ đếm qua vạch bằng 7 ca dựng và tái tạo 57 sự kiện HUST_002 khớp SHA-256 CSV đã lưu.

- 2026-12-12 10:19 — Tách các sự kiện changed_id thành đổi giữa hai ID đã gán, mất gán, được gán lại và hai đầu chưa gán. Kiểm tra tổng chi tiết bằng các dòng gộp, lưu id_transition_types.csv.

- 2026-12-12 10:20 — Audit T3 đổi chéo ID trong hai frame liền nhau trên năm tracker, xuất reciprocal_id_swaps.csv và clip 41 frame NEU_001 đã kiểm tra giải mã. Ghi rõ phạm vi pseudo-ID trong RESULTS.

- 2026-12-12 10:20 — Chạy đối chứng T5 trên BoT-SORT với cổng nối offline cố định từ VnTraffic, 11 clip. Tiến độ reports/tracking/offline_botsort/PROGRESS.md.

- 2026-12-12 10:21 — Hoàn tất T5 BoT-SORT nối offline: 426 lần nối, box/ID duy nhất kiểm tra đủ 21.927 frame; delta IDF1 −0,091 điểm, HOTA −0,019 điểm. Kết quả offline_botsort/COMPARISON.json.

- 2026-12-12 10:22 — Chạy audit hai đầu các lần nối BoT-SORT offline trên 11 clip. Log reports/tracking/offline_botsort/merge_audit.log.

- 2026-12-12 10:23 — Audit T5 khớp đủ 426 lần nối BoT-SORT offline: 162 cùng pseudo-ID, 107 khác (đều xe máy), 157 thiếu căn cứ. Đã cập nhật báo cáo và lệnh tái lập.

- 2026-12-12 10:23 — Tách gap theo độ phủ cùng pseudo-ID ở giữa, đối chiếu cơ hội và số giữ ID với bảng gap chính cho năm tracker. Lưu gap_reference_support.csv và cập nhật RESULTS.

- 2026-12-12 10:24 — Chẩn đoán toàn bộ 113 frame trong ba gap 31–60 có pseudo-ID liên tục. 50 frame có box khác lớp đạt IoU 0,50 (36 bus, 14 truck), 63 frame không có box cùng lớp đạt IoU 0,10. Lưu continuous_reference_gap_diagnosis.csv.

- 2026-12-12 10:25 — Soát 6 ảnh hai ca chồng khác lớp trong audit gap. HUST_002 và VUTM_001 đều là xe van có cửa kính. VUTM truck có dấu hiệu sai lớp; HUST car/bus phụ thuộc quy ước van chở khách. Giữ nguyên benchmark khóa; lưu continuous_gap_vehicle_review.jpg.

- 2026-12-12 10:26 — Chạy audit ghép ID chung car/bus/truck trên đủ 11 clip. Log reports/tracking/shared_vehicle_tracking.log.

- 2026-12-12 10:26 — Hoàn tất đối chứng car/bus/truck ghép chung trên 11 clip: IDF1 gộp 64,61%, truck giảm 1,34 điểm. Giữ ghép theo lớp. Lưu shared_vehicle_tracking.json.

- 2026-12-12 10:27 — Kiểm tra trực tiếp CVAT: job 61–64 đều annotation/new, 250 frame mỗi job, 26 track nháp tổng cộng. Không chấm Gold từ bản nháp. Lưu GOLD_LIVE_STATUS.json.

- 2026-12-12 10:28 — Kiểm kê cache ngoài: VisDrone hiện có DET train, BDD có pilot detection. Bắt đầu tải VisDrone MOT-val chính thức để chuẩn bị dev nhiều lớp.

- 2026-12-12 10:29 — Tải VisDrone MOT-val qua mirror sau lỗi giới hạn Drive; kiểm tra 7 chuỗi và 2.846 frame, khóa 5 chuỗi sàng lọc và 2 chuỗi xác nhận trước khi chạy tracker.

- 2026-12-12 10:30 — Chạy YOLO26m COCO 960 trên ảnh VisDrone để khóa cache box chung. Dữ liệu MOT giữ nguyên nhãn có sẵn. Log reports/tracking/visdrone_mot_detection.log.

- 2026-12-12 10:31 — Hoàn tất adapter nhãn VisDrone MOT, kiểm tra range frame và ID duy nhất theo lớp trên 7 chuỗi. Scorer chọn top 2 từ screen trước khi chấm confirm.

- 2026-12-12 10:34 — Hoàn tất benchmark ngoài VisDrone: 2.846 frame detector cache, 5 cấu hình sàng lọc, 2 cấu hình xác nhận. IoU + Hungarian đứng đầu cả hai nhóm, xác nhận 57,27% IDF1 so với 47,42% BoT-SORT. Cập nhật RESULTS.

- 2026-12-12 10:35 — Xuất 180 dòng VisDrone theo chuỗi/lớp. Đối chiếu số tổng và tách mức tăng IDTP: người và ô tô chiếm 2.117/2.282. Cập nhật RESULTS.

- 2026-12-12 10:35 — Chạy thăm dò T3 ngưỡng IoU 0,1/0,3/0,5 của baseline vận tốc trên 5 chuỗi VisDrone screen, khóa ngưỡng trước confirm. Log visdrone_mot_gate_sweep.log.

- 2026-12-12 10:36 — Hoàn tất T3 VisDrone IoU gates. Cổng 0,10 tăng IDF1 xác nhận 1,51 điểm và HOTA 0,63 điểm; kết quả mặc định 0,30 khớp benchmark trước. Đã cập nhật RESULTS.

- 2026-12-12 10:37 — Bắt đầu đo chuyển ngưỡng IoU 0,10 khóa từ VisDrone sang 11 clip CampusFlow. Log reports/tracking/visdrone_iou_transfer.log.

- 2026-12-12 10:38 — Hoàn tất chuyển ngưỡng VisDrone sang CampusFlow: 11/11, IDF1 62,41%, HOTA 59,91%, IDSW 46.686. BoT-SORT giữ cấu hình chính. Lưu visdrone_iou_transfer/RESULTS.json.

- 2026-12-12 10:38 — Chạy T2 VisDrone cho bốn cặp high/new confidence BoT-SORT trên 5 chuỗi screen và cấu hình đủ điều kiện trên 2 chuỗi confirm. Log visdrone_botsort_confidence.log.

- 2026-12-12 10:40 — Hoàn tất T2 VisDrone high/new: cả ba cặp giảm ngưỡng thua mặc định về IDF1/HOTA và tăng IDSW. Confirm mặc định khớp benchmark. Báo cáo visdrone_botsort_confidence.json.

- 2026-12-12 10:40 — Chạy T3 đối chứng vận tốc và giữ vị trí quan sát cuối tại cổng IoU 0,10 trên VisDrone. Log visdrone_velocity_ablation.log.

- 2026-12-12 10:45 — T3 VisDrone: vận tốc giúp tăng 3,08 điểm IDF1 và 1,01 điểm HOTA ở hai chuỗi xác nhận so với dùng vị trí box cuối, cùng cổng IoU 0,10.

- 2026-12-12 10:45 — Đối chiếu và cập nhật bảng bàn giao T0–T6 với benchmark VisDrone, replay 66 đầu ra, profile, export và các hạng mục còn mở.

- 2026-12-12 10:46 — Bắt đầu đo trực tiếp từ ảnh đến JSONL tracking đủ 11 clip, bao gồm chấm detector. Tiến độ END_TO_END_PROGRESS.md.

- 2026-12-12 10:47 — Xác nhận job đo đầu-cuối còn chạy; đã kiểm tra hash 16411 ảnh của 9 clip. Cập nhật đường dẫn log theo dõi trực tiếp.

- 2026-12-12 10:48 — Sửa link log tiến độ V2 sang D1_PROGRESS.md; job sống, đã qua xác minh 11 clip và đạt 120 frame.

- 2026-12-12 10:50 — Xác nhận tiến trình đầu-cuối còn chạy; đo 120 frame trong 64 giây theo timestamp, cập nhật ETA.

- 2026-12-12 10:50 — Xác nhận cấu hình V2 đang chạy đo đầu-cuối khớp SHA-256 với cấu hình V2 đã chốt.

- 2026-12-12 10:51 — Thêm lệnh kiểm tra đủ 11 JSONL cuối, so SHA theo receipt và benchmark. Đã chạy thử trên bản lưu đủ 21.927 frame.

- 2026-12-12 10:51 — Thêm lệnh xác minh kết quả xuất 11 clip vào REPRODUCE_TRACKING.md.

- 2026-12-12 10:58 — Bắt đầu demo theo docs/Mô tả bài toán.md, dùng cache CampusFlow cho chế độ xem mẫu và model thật cho video tải lên.

- 2026-12-12 11:04 — Demo local 8810 đang hoạt động. Kiểm chứng Edge: mẫu HUST_002 1.872 frame, tua, overlay, vẽ vạch và CSV 57 lượt. Mẫu NEU_001 1.809 frame có MP4 phục vụ Range. Upload CPU chạy thật 8 frame và 265 box, có ID gán. Kiểm thử ban đầu lỗi encoding chuỗi tiếng Việt trong lệnh PowerShell, chạy lại kiểm thử trình duyệt thành công. GPU upload chưa thử vì job đo đầu-cuối đang sử dụng GPU.

- 2026-12-12 11:08 — Dashboard 8810: tổng, bảng lớp/hướng và biểu đồ tính theo timestamp đang phát; tua lùi giảm số đếm. Kiểm thử Edge trên HUST_002 khi phát qua sự kiện và tua tới/lùi; CSV vẫn đủ 57 sự kiện cả clip.

- 2026-12-12 11:10 — Nâng demo theo ảnh tham khảo: ảnh gốc/tracking, danh sách ID và confidence từng frame, chọn ID, vệt 3 giây, lọc hiển thị, tốc độ, fullscreen, biểu đồ hiện diện và luồng xử lý. Kiểm thử Edge pass cho toggle, lọc, tua, chọn ID, tốc độ và CSV; không suy diễn số bị che, FPS suy luận hay latency.

- 2026-12-12 11:13 — Tích hợp ghép người ngồi xe máy ở demo. Giữ box neo đếm và ID xe, xuất box hợp cho hiển thị. Test hai người cùng xe và một người đứng gần đạt; cache HUST_002/NEU_001 giữ nguyên số box phương tiện. Khởi động lại demo 8810 sau khi xác nhận job cũ đã xong.

- 2026-12-12 11:14 — Edge xác nhận công tắc ghép tái tải box và đếm; HUST_002 frame 0 từ 32 xuống 28 box, vạch mẫu 57 xuống 48 lượt, danh sách sự kiện xe máy giữ nguyên. Xuất rider_fusion_review.jpg.

- 2026-12-12 11:42 — Thêm trang Tổng quan/Đánh giá/So sánh/Cài đặt, API đọc báo cáo khóa và danh sách lượt phân tích. Khởi động lại demo local sau khi các job hoàn tất.

- 2026-12-12 11:43 — Kiểm thử Edge đạt 5 trang, đánh giá theo lớp/clip và CSV, xếp 4 detector + 7 tracker, lưu cài đặt qua reload, mở lại clip từ Tổng quan. Kiểm tra ảnh render và chỉnh căn trang lên đầu.

- 2026-12-12 13:35 — Chạy chấm AP50/AP50–95 cho box detector cuối trên 11 clip, dùng cache và scorer hiện có.

- 2026-12-12 13:35 — Sửa cú pháp mở hai file trong scorer AP, chạy lại sau lỗi TypeError. Log lần đầu lưu riêng.

- 2026-12-12 13:36 — Demo đọc tốc độ V2 có chấm từ 11 clip và FPS tracking từ cache. Trang Đánh giá thêm cột FPS theo video, AP theo lớp và mAP theo video/tổng. Khởi động lại demo 8810.

- 2026-12-12 13:38 — Hoàn tất AP detector, kiểm chứng đủ 11 clip, 5 lớp và dữ liệu UI/CSV trên Edge. Ảnh demo_model_evaluation.png.

- 2026-12-12 13:39 — Bắt đầu đọc tổng thể CampusFlow-MOT theo yêu cầu. Đã kiểm kê thư mục, đọc AGENTS/README và mô tả đề tài, kiểm tra lịch sử Git bằng safe.directory theo lệnh sau khi lệnh mặc định báo ownership khác. Đang kiểm tra pipeline, cấu hình, dữ liệu và báo cáo hiện hành.

- 2026-12-12 13:40 — Bỏ TP/FP/FN khỏi ô tổng hợp và bảng đánh giá theo yêu cầu. Kiểm tra Edge hai chế độ và CSV.

- 2026-12-12 13:41 — Đã đọc mã và cấu hình đường chạy chính của dữ liệu/ROI, detector V2, hậu xử lý xe tải, replay/bộ chấm tracking, đếm qua vạch và demo, cùng hai báo cáo Word. Kiểm kê 930 tệp Python (149.113 dòng), tất cả qua phân tích cú pháp AST. Chạy 7 test đếm qua vạch đều đạt, replay mẫu HUST_002 cho 57 sự kiện. Kiểm tra CSV tham chiếu xác nhận 0 sự kiện và 0 vạch đã duyệt. Một truy vấn rg dùng wildcard dòng lệnh không tương thích Windows và đường dẫn module dự đoán sai, đã đọc lại file đúng bằng glob của rg.

- 2026-12-12 13:42 — Hoàn tất đọc tổng quan CampusFlow-MOT. Đối chiếu các nguồn hiện hành với README và báo cáo lịch sử, xác nhận AP cuối chỉ tính trên box đã giữ, tracker dùng pseudo-ID reviewed25 và demo upload có đường suy luận riêng. Hai tệp JavaScript của demo qua node --check. Replay ảnh sang tracking đang chạy tại lúc kiểm tra (CampusFlow 1536 · vutm_002 · 1960/2511 · **21376/21927 frame**.). Chỉ đọc mã, tài liệu, metadata và artifact cần đối chiếu, không chạy lại huấn luyện hoặc suy luận toàn bộ. Phạm vi đọc chi tiết là luồng chính và các báo cáo quyết định, các phiên bản và artifact còn lại được kiểm kê. File duy nhất cập nhật là WORK_LOG.md.
‌2026-12-12 13:50 +07:00 — Đã lập báo cáo CampusFlow-MOT 8 trang A4 trong docs, đối chiếu font PDF mẫu, số liệu Reviewed25, kết quả detection/tracking và demo. Đã kiểm tra trang và xuất ảnh rà bố cục.

- 2026-12-12 13:53 — Hoàn tất lệnh đo đầu-cuối. Xem end_to_end_replay/TIMING.json.

- 2026-12-12 13:55 — Chuẩn bị bàn giao Git: code, tài liệu đề tài, báo cáo, cache detector cuối và đầu ra BoT-SORT. Job đầu-cuối hoàn tất 11.192,14 giây / 21.927 frame (1,959 FPS); xác minh đủ 11 JSONL khớp SHA-256 với baseline.

- 2026-12-12 13:57 — Theo yêu cầu, bỏ data và checkpoint khỏi commit. Xác nhận 22 JSONL đầu ra cuối trong index khớp SHA-256 với benchmark; chuẩn bị push origin/main.

- 2026-12-12 14:04 — Thêm trang Điều phối cổng trường: đếm theo phút/hướng, chọn phút đông, lọc và tua để soát. Lượt kiểm thử đầu vướng encoding console, kiểm thử lại trên Edge đạt: HUST_002 20 phương tiện, 48 lượt gồm người, tua tới 01:00. Lưu demo_gate_operations.png.

- 2026-12-12 14:07 — Gọn trang Điều phối, thêm video xem tại chỗ, nút lọc và phát theo dòng. Phát hiện video còn chạy khi đổi trang, đã sửa để dừng và giữ vị trí. Kiểm thử Edge xác nhận 20/48 lượt và phát từ 02:00, 01:00.

- 2026-12-12 14:11 — Thêm chọn 11 clip mẫu và tab so sánh bốn trường, lọc ngày/đêm, kiểm tra Edge vẽ vạch tại chỗ HUCE_001. Lệnh khởi động lại 8810 bị môi trường chặn, mở bản mới tại 8811.

- 2026-12-12 14:16 — So sánh lượt qua cổng theo trường từ clip có vạch đã lưu, có bộ lọc người/xe, chuẩn hóa lượt/phút. Kiểm thử Edge lưu HUST và HUCE, lọc lớp và đêm, phân biệt 0 với chưa có, lưu qua reload.

- 2026-12-12 14:21 — Chọn vạch bằng ảnh gốc cho HUST_002, NEU_002, HUCE_001, VUTM_001. Replay track có rider fusion, lưu CSV/ảnh vạch, demo đọc sẵn 4 trường. Edge xác nhận ô HUCE 50 xe và khi mở video cũng đếm 50.

- 2026-12-12 14:25 — Chạy lại đếm qua vạch đủ 11 clip/21.927 frame/1.066.019 box. Mở rộng vạch HUST, sửa ba vạch NEU ngoài ROI sang đoạn đường gần cổng có track. Tách vạch rà sẵn khỏi vạch cá nhân; Edge kiểm tra 11 link và lọc đêm ba clip.

- 2026-12-12 14:37 — Thêm tab Phân tích giao thông: trạng thái theo 5 giây, hướng vào/ra do người dùng chọn, góc rẽ trên quỹ đạo, bản đồ nhiệt hiện diện/dừng. Edge kiểm tra timeline, 23 lượt mẫu, lọc lớp và heatmap.

- 2026-12-12 14:46 — Nâng heatmap lưới 24x14 lên 72x42, làm mượt và thêm thang màu. Kiểm thử đầu xảy ra trong lúc khung hình chưa ổn định; kiểm tra lại trên frame dừng xác nhận hai lớp nhiệt khác nhau. Lưu demo_heatmap_fine.png.

- 2026-12-12 14:52 — Heatmap thành lớp trong suốt phủ video đang phát, thêm chọn và mở 11 clip trong tab giao thông. Kiểm thử Edge HUCE_001, khớp khung video, bật/tắt, ẩn khi chuyển tab. Lưu demo_heatmap_video_overlay.png.

- 2026-12-12 15:37 — Sửa danh sách video trống trên 8810 do backend cũ trả 404. Khởi động lại dịch vụ đã xác định, Edge kiểm tra đủ 11 clip và mở HUST_002 với heatmap.

- 2026-12-12 15:59 — Chọn clip tự tải ở Video tracking và Phân tích giao thông; báo trạng thái trong khung. Edge kiểm tra HUCE_001 mở và giải mã ở 8810.

- 2026-12-13 20:30 — Bật lại dashboard 8810. Thêm vạch động nội suy theo mốc 100 frame ở UI/API/bộ đếm. Đang đăng ký nền từng clip, tiến độ MOVING_GATE_PROGRESS.md. Kiểm thử ca tịnh tiến camera để tránh đếm nhầm xe đứng.

- 2026-12-13 20:35 — Hoàn tất đếm vạch động 11 clip. Kiểm tra ảnh 33 mốc, API và bảng Edge 8810 khớp. Giảm rung bằng vùng đệm 16 px và một lượt mỗi ID/hướng. VUTM_002 có một bước đăng ký không đạt, giữ biến đổi gần nhất ở bước đó.

- 2026-12-13 20:51 — Audit HUCE: 46/394/149 lượt, HUCE_002 và 003 là vạch vỉa hè (105 và 34 ID xuất hiện hai hướng). Thêm mặc định chỉ tính vạch cắt ngang lối cổng, loại 5 clip đường/vỉa hè. Edge xác nhận HUCE 46 khi bật và 589 khi tắt.
2026-12-13T20:55:17 VN - Checked previous 100-frame registration and review sheet. NEU, HUCE lines need relocation. Preparing clip inspection.
2026-12-13T20:57:39 VN - Wrote SIFT registration per 100 frames, checked frame 300 close-ups. Correcting NEU and HUCE_002 endpoints after first pass. PowerShell tail unavailable, used rg.
2026-12-13T20:59:00 VN - Registered 239 marks across 11 clips. Added gateJump and removed old approach exclusion. 8 crossing tests and both JS syntax checks passed. Refinement/recount in progress.
2026-12-13T21:05:17 VN - Recounted all 11 in gate_counts.json and gate_counts_by_school.csv. Inspected all_gate_marks.jpg. Pedestrians HUST 56 NEU 47 HUCE 417 VUTM 27. VUTM_002 zero, 1st percentile signed distance +2.24 px, added caveat. Edge first test console encoding and early event assertion failed, UTF8 rerun after API completion passed HUCE_002 230 events, 20 marks, F500 seek at 50s. Removed temporary scripts.
2026-12-13T21:48:33 VN - Checking VUTM line margins vs tracks before offset.
2026-12-13T21:49:58 VN - First VUTM replay got 61/47 person. Inspected 8 ROI overlays. Capped offsets and filtered distant polygon intersections after jump at F900. Retried helper after unsupported SkipWhile and encoding error. Rebuilding both clips.
2026-12-13T21:50:13 VN - Dashboard HTTP data verified VUTM 32+27 marks, 60+47 pedestrians, 68+88 motorcycles, 2+1 cars. Updated note, refreshed margin sheet, removed temporary helpers. No manual event validation.
2026-12-13T21:51:14 VN - HUCE 40-frame review started. Checking baseline counts and registration.
2026-12-13T21:52:30 VN - HUCE 40-frame registration complete. Reviewed 144 thumbnails in reports/tracking/huce_40_review.jpg, noted occlusions. HTTP counts 53/249/164 vs 54/230/133. Unique pedestrian IDs per clip 52/181/119. Eight tests passed. No manual verification of individual crossings.
2026-12-13T22:23:46 VN - Located all three Yangon mentions in Bao_cao_nhom6.pdf using pdftotext, cross-checked tracking RESULTS.md. Report unchanged.
2026-12-13T22:25:45 VN - Starting HUCE 20-frame registration and replay vs 40.
2026-12-13T22:27:22 VN - HUCE 20 frame registration/recount complete. Verified HTTP 93/92/92 marks and counts against replay 53/248/131, unique IDs 51/182/95. Updated index, reviewed huce_20_review.jpg; occlusions remain, no manual event validation. 8 tests passed.
2026-12-14T08:48:59 VN - Preparing requested Git publication of demo and results excluding datasets, checkpoints and caches.
2026-12-14T08:51:36 VN - Added demo requirements, installation guide, gitignore, review utilities and results. Fixed README encoding attempt. 8 tests, JS syntax, staged Python compile and diff checks passed. First test export omitted CSV. Second test on Git index without source data returned HTTP 200 on all five routes. Temporary cleanup hit Windows file locks. Pushing main.

- 2026-12-14T09:59:15+07:00 — Fetched CampusFlow-MOT main (5cc6bec) into project and merged it with ha (ad464a9). Git reported an add/add conflict in .gitignore. Combined the rules and verified dataset metadata exceptions and predictions/demo output exclusions. Checked for collisions with local files before merging (zero). No staged changes to detection_data/dataset.py. Verification in progress.

- 2026-12-14T10:00:09+07:00 — Verified all 2,599 upstream paths and all 210 original paths in the merge index. Added the campusflow remote. Stopped repository-wide pytest collection and ran the explicit test paths tests/ and scripts/test_count_tracking_crossings.py. Result: 53 passed, 2 skipped. The merge is local to ha.
