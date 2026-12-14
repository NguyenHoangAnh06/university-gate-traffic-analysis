# Micro F1

Replay D1 hoàn tất · 21927/21927 frame · 2026-12-10T18:33:06+07:00

[Log](replay.log)

[Tiến độ xuất cache dev](D1_PROGRESS.md) · [Log chạy dev](dev_stdout.log) · [Log lỗi dev](dev_stderr.log)

Đã quét 17 ngưỡng trên 372 frame dev. [Kết quả](rlivit_threshold_probe.json)

Đã phân tích đủ 2.588 FN trên cache dev. [Bảng phân tích](rlivit_miss_audit.csv)

Đã replay audit trước/sau gộp trên đủ 372 frame. [Bảng lỗi](rlivit_premerge_miss_audit.csv) · [Log inference](D1_PROGRESS.md)

[Lượt D1 ảnh toàn khung 1280](full1280/D1_PROGRESS.md)

Lượt 1280 đã hoàn tất. [Kết quả quét ngưỡng](full1280/rlivit_threshold_probe.json)

[Thử dải crop bổ sung 48–86% chiều cao](full1280_extra_band/D1_PROGRESS.md)

Đã hoàn tất dải crop bổ sung. [Kết quả](full1280_extra_band/rlivit_threshold_probe.json)

Đã quét IoU gộp box. [Kết quả](full1280/merge_probe.json)

[BDD tối 960](bdd_dark/D1_PROGRESS.md) · [BDD tối 1280](full1280/bdd_dark/D1_PROGRESS.md)

Đã hoàn tất đối chứng BDD tối. [960](bdd_dark/fixed_threshold_results.json) · [1280](full1280/bdd_dark/fixed_threshold_results.json)

[YOLOv8m trên R-LiViT](yolov8m/D1_PROGRESS.md)

Đã chấm thử ghép YOLOv8m. [Kết quả](yolov8m/ensemble_probe.json)

Đã thử dùng frame lân cận trên R-LiViT. [Kết quả](full1280/temporal_stride4_probe.json)

[Chấm ứng viên 1280 trên 11 clip CampusFlow](campusflow_1280/D1_PROGRESS.md)

[Bảng theo lớp và cỡ box của các clip đã chấm](campusflow_1280/class_size_comparison.csv)

[Kết quả gộp trên các clip đã xong](campusflow_1280/paired_summary.json)

[Bảng phân tích FP trên các clip đã chấm](campusflow_1280/fp_audit.csv)

[Danh sách ảnh đối chiếu](campusflow_1280/examples.json)

[Ảnh ví dụ box trùng](campusflow_1280/fp_examples.json)

[Bảng đối chiếu hai nguồn dev](external_comparison.csv)

[Chuẩn bị dev R-LiViT vị trí 3 và 7](rlivit_more_cameras/PROGRESS.md)

[Đối chứng camera bổ sung 960](rlivit_more_cameras/D1_PROGRESS.md) · [1280](full1280/rlivit_more_cameras/D1_PROGRESS.md)

[Bảng so sánh tự cập nhật](campusflow_1280/COMPARISON.md)

[Micro F1 gộp theo lớp](campusflow_1280/per_class_comparison.csv)

[Tiến độ đo tốc độ 960 / 1280](campusflow_1280/paired_speed/SPEED_PROGRESS.md)

[Báo cáo kết quả micro F1](RESULTS.md)

Hoàn tất lượt chấm CampusFlow, đối chứng ngoài và đo FPS. [Báo cáo](RESULTS.md)
