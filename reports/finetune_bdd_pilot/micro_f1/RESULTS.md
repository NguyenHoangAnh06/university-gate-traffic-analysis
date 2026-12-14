# Best verified CampusFlow configuration

**84.84% micro F1** on 11 locked videos (21,927 frames) with YOLO26x 1536, three 960 crops, full-frame confidence 0.10, crop confidence 0.50, crop merge anchors at 0.25 and final class-wise NMS at IoU 0.55. Precision is 87.44% and recall is 82.40%. The measured throughput including scoring and output is 2.74 FPS.

Relative to shared confidence 0.25, F1 increased by **2.89 percentage points**, with a paired clip-bootstrap 95% interval of **+1.33 to +4.25 points**. Day increased from 83.78% to 86.19% and dark from 77.80% to 81.89%. Nine clips improved. The detector recovered 104,098 additional reference boxes and added 71,447 false positives under the locked labels. Person and motorcycle improved, while car, bus and truck F1 declined.

[Full paired comparison](campusflow_next/source_transfer/paired_summary.json) · [Frozen configuration](campusflow_next/source_transfer/run/frozen_config.json) · [Runtime verification](campusflow_next/source_transfer/environment_verification.json)

On the same benchmark, a class-wise replay using shared confidence for bus and truck scored **84.91%**, removing 1,821 false positives while losing 45 true positives. The gain of 0.067 percentage points has a paired clip-bootstrap interval of +0.021 to +0.126 points. This exploratory comparison uses the known benchmark. It is tracked separately from the frozen 84.84% run.

[Class-wise replay](campusflow_next/source_transfer/complete_class_composition.json) · [False-positive categories](campusflow_next/source_transfer/complete_fp_categories.csv)

## Shared confidence comparison

At shared confidence 0.25 and final class-wise NMS at IoU 0.55, YOLO26x reached **81.95% micro F1**, 92.90% precision and 73.31% recall. NMS adds 0.64 percentage points to the shared-confidence configuration, with a paired clip-bootstrap 95% interval of +0.57 to +0.72 points. All 11 clips improve.

The integrated NMS function reproduced the same counts on the cached predictions. Direct image inference is tracked separately.

[Clip scores](campusflow_next/nms_055_clips.csv) · [Class scores](campusflow_next/nms_055_classes.json) · [Bootstrap](campusflow_next/nms_055_bootstrap.json) · [Direct run](campusflow_next/nms_direct/PROGRESS.md)

## YOLO26x 1536 · Locked CampusFlow benchmark

YOLO26x with full-frame input 1536, three 960 crops and confidence 0.25 reached **81.31% micro F1**, with **90.56% precision** and **73.78% recall**. This is a **+6.24 pp** gain over YOLO26m D1 1280 at the same threshold. Verified coverage is 11 clips and 21,927 frames. All clips improved. The paired 95% clip bootstrap interval is **+5.19 to +7.19 pp**.

Day micro F1 is **83.10%** and dark micro F1 is **77.26%**. Person F1 improved **6.03 pp** and motorcycle improved **7.11 pp**. Bus declined **4.76 pp** and truck declined **3.32 pp**. The full run averaged **2.85 FPS** including scoring and output.

The two gamma variants scored below original images on the paired 564-frame night dev sample. Crop-edge and overlap experiments are tracked in the execution status.

[Paired clips](campusflow_next/paired_video_scores.csv) · [Lighting breakdown](campusflow_next/paired_group_scores.csv) · [Classes and bootstrap](campusflow_next/paired_bootstrap_and_classes.json) · [FP audit](campusflow_next/paired_fp_audit.csv) · [Throughput](campusflow_next/throughput.csv) · [Execution status](NEXT_EXECUTION_STATUS.md)

# Tối ưu micro F1 trên CampusFlow

D1 dùng ảnh toàn khung 1280, ba crop 960 ở dải 25–63% chiều cao, confidence 0,25 và IoU gộp 0,45 đạt **75,07% micro F1** trên đủ **21.927 frame của 11 clip** có ROI. D1 960 đạt **69,68%**. Mức tăng **5,39 điểm phần trăm** xuất hiện trên từng clip, với khoảng bootstrap ghép cặp theo clip **+3,78 đến +6,91 điểm**. Điểm được tính với reviewed25 ở IoU 0,50, trên năm lớp. [Bảng theo clip và nhóm sáng tối](campusflow_1280/COMPARISON.md) · [Cấu hình khóa](campusflow_1280/frozen_config.json)

| Chỉ số | D1 960 | D1 1280 |
|---|---:|---:|
| Precision | 90,46% | 90,29% |
| Recall | 56,67% | 64,25% |
| TP | 649.380 | 736.263 |
| FP | 68.517 | 79.222 |
| FN | 496.578 | 409.695 |
| F1 sáng | 71,92% | 77,36% |
| F1 tối | 64,50% | 69,77% |

Người và xe máy cỡ vừa đóng góp **69.941 TP tăng thêm**, khoảng **80,5%** mức tăng ròng. Đây cũng là hai nhóm còn nhiều FN nhất, với lần lượt **165.149** và **116.182** FN. F1 xe tải giảm từ **31,16% xuống 26,39%**. [Bảng theo lớp](campusflow_1280/per_class_comparison.csv) · [Chi tiết theo kích thước](campusflow_1280/class_size_comparison.csv) · [Ảnh mẫu](campusflow_1280/VISUAL_AUDIT.md)

## Kết quả các nhánh dev

- Trên 372 frame camera R-LiViT, ở confidence 0,25, nâng ảnh toàn khung lên 1280 tăng F1 từ 53,70% lên 56,10%. Tối ưu ngưỡng theo lớp ngay trên camera này đạt 58,80%. Trên 512 ảnh BDD tối, bản 1280 giảm từ 58,82% xuống 56,88% ở cùng ngưỡng 0,25. Hạ ngưỡng xuống 0,10 làm giảm F1 ở cả hai độ phân giải khi chấm BDD. [Bảng đối chứng](external_comparison.csv)
- Trên camera R-LiViT đầu tiên, thêm dải crop thấp hơn, thay ngưỡng gộp, ghép YOLOv8m và dùng box điểm thấp có hỗ trợ từ frame lân cận đều cho mức tăng rất nhỏ hoặc giảm điểm so với cấu hình tương ứng. [Crop](full1280_extra_band/rlivit_threshold_probe.json) · [IoU gộp](full1280/merge_probe.json) · [Ghép YOLOv8m](yolov8m/ensemble_probe.json) · [Thông tin thời gian](full1280/temporal_stride4_probe.json)
- Trong 2.588 FN trên cache R-LiViT gốc, 1.087 có box đúng lớp đạt IoU 0,50 nhưng dưới confidence. Gộp box trực tiếp làm mất bốn ứng viên đúng đủ IoU. Kết quả dùng đầu ra detector sau xử lý nội bộ và sau bộ lọc mép crop. [Chi tiết](rlivit_premerge_miss_audit.csv)

Chọn bản 1280 ở confidence 0,25 khi ưu tiên micro F1 trên các góc CampusFlow đã chấm. Các kết quả giữa hai bộ dev khác nhau, nên mức tăng trên góc camera mới vẫn cần đối chứng. Trên 564 ảnh tối của hai vị trí bổ sung, tăng độ phân giải giảm micro F1 từ 49,42% xuống 46,55% ở confidence 0,25, và từ 52,04% xuống 50,02% ở confidence 0,10. Ở ngưỡng 0,25, hai vị trí giảm lần lượt 1,03 và 3,72 điểm phần trăm.  [Tiến độ](PROGRESS.md)

Phân tích đủ 11 clip đã đối chiếu lại tổng FP của cả hai bản. Trong 10.705 FP tăng thêm, 5.798 là box trùng, 3.114 là box đúng lớp nhưng lệch vị trí, 74 chồng lên nhãn lớp khác và 1.719 thuộc các trường hợp chưa ghép còn lại. Đây là mức chênh lệch ròng theo nhóm. [Bảng FP](campusflow_1280/fp_audit.csv) · [Danh sách ảnh FP](campusflow_1280/fp_examples.json)


[Kết quả đối chứng theo vị trí camera](rlivit_more_cameras/paired_comparison.csv)


## Tốc độ trên RTX 4050 Laptop

Trên cùng 528 frame mẫu từ 11 clip, D1 960 đạt **5,88 FPS** và D1 1280 đạt **5,12 FPS**. Bản 1280 giảm thông lượng khoảng **13,0%**. Phép đo tính từ đọc JPEG đến xuất box trong bộ nhớ, gồm cả crop, ROI và gộp box. [Số liệu theo clip](campusflow_1280/paired_speed/speed.csv) · [Tổng hợp](campusflow_1280/paired_speed/summary.json)

## Quyết định về fine-tune

Trên dev R-LiViT, bản 1280 còn 2.481 FN. Trong đó 1.118 đã có box đúng lớp đủ IoU nhưng dưới ngưỡng, 915 thiếu box đúng lớp có IoU từ 0,30 trở lên, 326 có box đúng lớp IoU từ 0,30 đến dưới 0,50 và 122 thuộc các nhóm còn lại. Nhóm thiếu box đúng lớp đủ gần chiếm 36,9%, nên đợt này giữ checkpoint COCO theo điều kiện mở nhánh fine-tune. Phép thử theo thời gian dùng mẫu cách bốn chỉ số frame, vì vậy hiệu quả với chuỗi liên tiếp 10 FPS vẫn chưa được xác minh. [Audit 1280 trước và sau gộp](full1280/rlivit_premerge_miss_audit.csv)


## Same-class NMS follow-up

YOLO26x 1536 at confidence 0.25 with final NMS IoU 0.55 reached **81.95% micro F1** on the same locked 11 clips, with 92.90% precision and 73.31% recall. [Paired clip scores](campusflow_next/nms_055_clips.csv).

