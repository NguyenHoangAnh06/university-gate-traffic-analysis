# VisDrone MOT dev

Official Google Drive download is quota limited. Downloading validation archive from the Hugging Face mirror. See visdrone_mot_mirror.log.

Download completed. SHA-256: E53571990DFC79229E0A8AE10264BC4FA604A027C44B06E3A097417E4FA55705

Verified ZIP inventory: 7 sequences, 2,846 images, 7 matching ID annotation files. Recorded screening/confirmation split before tracker runs in VISDRONE_MOT_INVENTORY.json.

Running YOLO26m inference at 960 on GPU to generate shared tracker detections. See visdrone_mot_detection.log.

VisDrone adapter verified all seven annotation files and within-frame identity uniqueness after class mapping. The scorer screens the registered methods on five clips, then runs only the two leading methods on the two locked confirmation clips.

Finished GPU detection for all 2,846 frames and tracking scores for 5 screening and 2 confirmation sequences. See visdrone_mot_benchmark.

CampusFlow transfer replay is running on the eleven locked caches. See visdrone_iou_transfer.log and visdrone_iou_transfer for per-clip outputs.

CampusFlow transfer completed on all 11 clips. IoU gate 0.10 improved the IoU baseline by 0.358 IDF1 points; BoT-SORT remains the selected CampusFlow configuration.

T3 velocity ablation finished on 7 sequences. See visdrone_velocity_ablation.json.
