[2026-12-10 20:21 GMT+7] Completed E1 grid replay on 936 cached frames across three held-out R-LiViT cameras. Fixed 49.78%, shared 52.47%, per-class 52.68% pooled micro F1. Exit 0. Output camera_thresholds.json.
[2026-12-10 20:22 GMT+7] E0 cached miss attribution verified for cameras 3 and 7. Combined with camera 1, 4,445 of 8,457 misses were below confidence. See ../full1280/rlivit_more_cameras/rlivit_premerge_miss_audit.csv.
2026-12-10 20:23 E2 merge replay running on three camera caches.
[2026-12-10 20:23 GMT+7] E2 hard suppression replay complete. 936 frames, exact prediction replay at IoU 0.45. Best pooled grid point merge IoU 0.35, confidence 0.1, F1 0.5285642866881789. See merge_cameras.json.
2026-12-10 20:24 GMT+7 E2 coordinate fusion running on three camera caches.
[2026-12-10 20:24 GMT+7] E2 coordinate fusion complete. 936 frames, paired prediction and reference counts verified across all 32 rows. Pooled F1 delta -0.011 to 0.159 pp. See merge_fusion_delta.csv.
2026-12-10 21:05 GMT+7 E2 linear Soft-NMS across full and crop boxes running.
[2026-12-10 21:05 GMT+7] E2 linear full/crop decay complete. See merge_cameras_soft.json.
