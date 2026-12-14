# B3 data access and label compatibility

## Da Nang fixed CCTV

The authors describe controlled access for non-commercial research by request to the corresponding author, Hoang Vu Tran. The paper describes 23,364 fixed-camera images including all five CampusFlow classes.
[Publisher full text and corresponding author](https://www.techscience.com/cmc/v88n1/67301/html)

Request the images, box annotations, category definitions, anonymized camera or clip identifiers, lighting metadata and the terms for publishing model weights and aggregate results. Camera or clip identifiers are needed to assign validation scenes independently of training. Ask for a small representative sample first if full access takes time. Request has not been sent.

## UIT-VinaDeveS22

Useful Vietnamese CCTV candidate with six source videos and day/night variation. The dataset paper lists vehicle categories but no person class. The dataset index links to a GitHub path that returned 404 when checked. If the data become available, it can support vehicle-only validation with a clip-level split. Joint five-class training needs person coverage or a training loss that ignores missing person annotations in this source.
[Dataset index](https://uit-together.github.io/datasets/) · [Dataset paper](https://ctujs.ctu.edu.vn/index.php/ctujs/article/download/461/612/3091)

## BMD-45

Downloaded the public validation annotations from release revision `3e3f6a0b4834d282890c34986216c487914c5dff`. The actual JSON has 10,194 images and 106,404 annotations across 13 categories. There is no person class. The dataset card says the two-wheeler box encloses the vehicle and rider, which conflicts with the reviewed CampusFlow convention of separate boxes. Do not map these directly into five-class training or use them to choose motorcycle IoU thresholds. Candidate use is a separately reported vehicle-only check for compatible classes after confirming taxonomy and camera split metadata.
[BMD-45 source repository](https://huggingface.co/datasets/iisc-aim/BMD-45)

## Decision

B3 remains conditional on suitable data. Continue the BDD100K and VisDrone comparison. Prefer the Da Nang dataset once shared. Keep the self-recorded clips reserved for the final CampusFlow evaluation.

## TrafficCAM validation review

Retrieved all 210 official validation JPG/JSON pairs across seven clip IDs. Reviewed three frames per clip in the three `trafficcam_audit_*.jpg` sheets. The visible motorcycle polygons enclose riders with the vehicle, and the rider does not get a separate pedestrian polygon in the reviewed examples. Several clips share visually identical viewpoints. All reviewed frames appear to be daylight.

Use the archive for qualitative camera-view comparisons. A motorcycle IoU or all-person precision score from the original polygons would not transfer to the CampusFlow annotation rules. To build a usable validation slice for the primary metric, select independent clips including true night scenes, add separate rider and vehicle boxes under the CampusFlow policy, and validate against those revised annotations before selecting thresholds.
[TrafficCAM official split and download](https://github.com/Math-ML-X/TrafficCAM/blob/main/TrafficCAM-download.md)

## Public alternatives checked on 2026-12-10

- VnTraffic: inspected the official Zenodo ZIP and verified MD5 a1a511436e55b8168928a6a278ae2ba7. Its single original clip has 501 annotated frames. MOT TXT contains 16,036 boxes and uses -1 in all three trailing fields for every row. JSON contains 205 tracks with only frame paths and coordinates. The package does not provide distinct car/motorcycle class labels or person annotations. Keep it for qualitative inspection. [Zenodo](https://zenodo.org/records/18195750)
- UrbanScene: public CC BY 4.0, with day and night images. The article describes iPhone photos gathered into subject folders and a broad traffic category. Camera-level splits and complete co-occurring five-class boxes would need verification before use. [Release](https://data.mendeley.com/datasets/5gt4fg4rvp/1) · [Data description](https://pmc.ncbi.nlm.nih.gov/articles/PMC11405908/)
- HCMUT-UAV: annotation taxonomy is motorbike and a unified four-wheeled class, collected at 50–80 m altitude. The available taxonomy does not support five-class training or validation. [Release](https://github.com/nhoanhsdh21-stack/HCMUT-UAV-dataset)

## Vietnam fixed-camera alternatives checked at 11:44

- Accident_Detect includes YOLO person, motorcycle, bus, car and truck classes. The repository export lists CC BY 4.0. Downloaded 12 real validation images and their matching labels from the public repository, then overlaid the boxes. Clear ordinary road users are omitted outside accident areas, including people, motorcycles and cars. Using the original full images as ordinary five-class train or dev data would treat visible road users as background. A manually completed clip-level validation subset is possible if separate independent scenes can be identified. [Source](https://github.com/K1ethoang/Accident_Detect) · [Audit image](b3_accident_detect_audit.jpg) · [Audit manifest](b3_accident_detect_audit.json)
- VN2V-Weather has matched elevated fixed views in HCMC across day and night. The dataset card lists four vehicle classes and no people. Repository metadata lists CVAT XMLs, but the direct official download for an evening annotation returned HTTP 401 during the audit. Full sample coverage is unverified. Potential four-class external check once files are accessible and coverage is verified. [Dataset card](https://huggingface.co/datasets/vehicle-research/multi-weather_traffic_data/blob/main/README.md)

## MIO-TCD external fixed-camera audit

Read the first 16 MiB of the official localization tar via HTTP range and matched 133 selected training images to a published annotation mirror. The selection required an in-bounds label for at least one target class. Visually checked the first 12 overlays against the image content. The sample includes 304 car, 87 articulated/single-unit truck and 47 bus boxes, versus only 10 motorcycle and 40 pedestrian boxes. There are also 49 generic motorized-vehicle boxes that require an ignore rule for a five-class assessment. The camera domain and the sampled highway geometry are North American. Suitable for exploratory C2 vehicle confusions after checking moving/static and ignored-label conventions. The sample does not qualify as the Vietnam B3 source or a reliable dark-small motorcycle dev set. [Official release](https://tcd.miovision.com/challenge/dataset.html) · [Annotation mirror](https://github.com/Rajat-Mehta/Vehicle-Detection-With-Ensembling/blob/master/data_set_files/gt_train.csv) · [Sample manifest](mio_tcd_camera_audit.json) · [Overlay](mio_tcd_camera_audit.jpg)

## B3 replacement on 2026-12-10 · R-LiViT RGB

Reviewed one annotated middle frame from each of the 11 ROI CampusFlow clips. Four campus groups include both high oblique and low fixed views. Distant objects, headlight glare and trees/gates/crowds are recurring. Reviewed25 represents riders and motorcycles with separate person and vehicle boxes in visible examples. The three dark clips contain 34,689 small person boxes and 15,919 small motorcycle boxes, counted per frame. [CampusFlow overlay](b3_campusflow_scene_audit.jpg)

R-LiViT RGB replaces the Da Nang dependency in the plan. Verified Zenodo file metadata and CC BY 4.0, opened the official RGB-T ZIP using byte ranges, verified VOC XML and sequence metadata, and downloaded seven genuine RGB/XML pairs from different locations and lighting conditions. The release exposes 200 sequences across eight location IDs, with night samples at IDs 1, 3 and 7. The overlays show near/far objects, night glare, pedestrians and vehicle boxes from fixed roadside viewpoints. The paper documents person and bicycle separation in RGB-T labels. Only one motorcycle appeared in the audit sample, so motorcycle/rider box coverage and objects visible only in thermal still require a targeted check before training. The source is less motorcycle-dense and visually different from campus streets in Vietnam. Prefer a location holdout with day/night support. Retain BDD to cover traffic classes and run the five-class B3 against B1 with the same budget. [Official release](https://doi.org/10.5281/zenodo.16356714) · [Paper](https://openaccess.thecvf.com/content/ICCV2025/html/Mirlach_R-LiViT_A_LiDAR-Visual-Thermal_Dataset_Enabling_Vulnerable_Road_User_Focused_Roadside_ICCV_2025_paper.html) · [RGB overlay](b3_rlivit_rgb_audit.jpg) · [Manifest](b3_rlivit_rgb_audit.json)

FishEye8K was considered for scooter density and fixed cameras. Its Bike taxonomy groups bicycles, motorcycles and scooters, so it needs instance relabeling to serve as five-class supervision. RSUD20K has a closer vehicle-box definition and mixed traffic, but was collected for autonomous driving and much of its train split is pseudo-labeled. Dhaka motorcycle violation data separately labels riders and bikes, but omits the complete five-class street annotations. [FishEye8K](https://github.com/MoyoG/FishEye8K) · [RSUD20K](https://github.com/hasibzunair/RSUD20K) · [Dhaka release](https://data.mendeley.com/datasets/ycv2mbph4b/1)
