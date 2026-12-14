# External sequence sources for E5 and E7

- TrafficMOT is fixed CCTV with separate motorcycle, pedestrian, bicycle, bus and truck classes. The public folder and its README were accessible. The public release lists 27 fully annotated training clips of 30 saved images, with source indices 0, 2, ..., 58. The public README does not give timestamps or source FPS. Use the material for annotation inspection and possible E7 dev. For E5, verify source cadence first. Check rider representation and the broader LMV/LCV classes before converting labels.
  [Paper](https://iris.uniroma1.it/retrieve/157117d5-49a3-4427-babf-e544fa43e96b/Liu_TrafficMOT_2024.pdf) | [Public release](https://drive.google.com/drive/folders/16h6P3oiMDtq3BtoT6rWdDz9rHnn3qBv7)
- LMOT supplies 20 FPS video with labels for all five scored classes plus bicycle. Its paired RGB views make sampling at 10 FPS and measuring low-light sensitivity feasible after verifying local sequence metadata. The project lists the public train and validation release on Baidu Drive. No local sequences have been verified.
  [Official LMOT release](https://github.com/xinzwang/LMOT)
- BDD100K MOT annotations are 5 FPS and can serve as a separate moving-camera stress test.
  [BDD100K paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Yu_BDD100K_A_Diverse_Driving_Dataset_for_Heterogeneous_Multitask_Learning_CVPR_2020_paper.pdf)
Sample check: 15 paired frames from five clips contain 482 boxes, including 168 motorcycles and 59 pedestrians. Three of the five clips reuse one viewpoint. The five mid-frame overlays show several motorcycle boxes that enclose the rider with no separate person box. Raw labels require adaptation or ignore regions before direct CampusFlow-style rider/motorcycle supervision. See trafficmot_sample/taxonomy_review.jpg.

The official LMOT share listing is accessible with its published access code. It exposes a separate 12,851,200-byte train/validation annotation archive and distinct dark RGB, dark RAW and well-lit RGB directories. Access to the file payload and frame cadence remain unverified.
