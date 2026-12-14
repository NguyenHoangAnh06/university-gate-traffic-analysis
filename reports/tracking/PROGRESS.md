# Tracking progress

- Full 11-clip run: [live progress](baselines/PROGRESS.md) and [process log](baselines.log).
- HUST_002: [five baseline metrics](smoke/baseline_metrics.json), [per-class table](smoke/metrics_by_clip_class.csv), [ID events](smoke/failure_events.csv), [BoT-SORT example](smoke/botsort60_hust_002_example.mp4).
- External 10 FPS pilots: [VnTraffic](vntraffic_pilot.json) and [Yangon](yangon_pilot.json).
- The full report and overlays are queued after all 55 baseline runs finish.

- VUTM parallel worker: [live progress](vutm_worker/PROGRESS.md) and [process log](vutm_worker.log).
- Appearance ablation on external sequences: [VnTraffic](vntraffic_appearance_pilot.json) and [Yangon](yangon_appearance_pilot.json).
- Long-gap visual review: [four before/after examples](baselines/long_gap_examples.jpg). Two-sided motion pilot: [Yangon](yangon_motion_pilot.json).
- Offline ByteTrack motion variant: [live progress](offline_motion/PROGRESS.md), [HUST_002 smoke](offline_smoke/results.json), [VnTraffic motion pilot](vntraffic_motion_pilot.json).
- Final baseline/offline comparison will be generated in FINAL_COMPARISON.json after all offline clips. [Comparison smoke test](offline_smoke/COMPARISON.json).
- ByteTrack lifecycle sweep on Yangon: [24 configurations and held-out result](yangon_lifecycle_sweep.json).
- Completed 55 sequential runs and 11 offline runs. [Full replay audit](REPLAY_AUDIT.json) passed all 66 clip/configuration pairs.
- [Full 11-clip gap and short-track audit](baselines/gap_recovery.csv) completed.
- All baseline, offline, HOTA comparison and replay checks completed. [Results](RESULTS.md).
- Learned appearance screening completed on three Yangon sequences. [Results](yangon_embedding_pilot.json).
- [BoT-SORT lifecycle sweep](yangon_botsort_sweep.json) completed on Yangon.
- [Gold review frame manifest](GOLD_REVIEW_FRAMES.csv). Paths relative to the repository root. Review identities independently, then join to tracker outputs by video and zero-based frame. All four segments are pending review.
- [Four image-only CVAT review archives](gold_review_packages/manifest.json) verified. Use GOLD_REVIEW_FRAMES.csv to map archive frame names to benchmark frames.
- [Implementation status by T0–T6](PLAN_IMPLEMENTATION_STATUS.md).
- [CampusFlow delayed-publication transfer experiment](CAMPUSFLOW_CONFIRMATION_PROGRESS.md).
- [HUST_002 line-count video demo](hust_002_crossings_demo.mp4) and [event CSV](hust_002_crossings_demo.csv).
- [Online BoT-SORT ReID experiment](ONLINE_REID_PROGRESS.md).
- [Track initialization threshold ablation](yangon_initialization.json).
- [Geometry association sweep](yangon_geometry.json).
- [Assigned short-track filtering ablation](SHORT_FILTER_PROGRESS.md).
- [Offline merge endpoint audit](MERGE_AUDIT_PROGRESS.md).
- [TrackTrack optional baseline](tracktrack_optional/PROGRESS.md).
- [Expanded metrics export](METRIC_EXPORT_PROGRESS.md).

- CPU latency and peak working set on all 11 locked clips. [Live per-clip log](profile_botsort.log) and [measurements saved after each clip](profile_botsort.json).
