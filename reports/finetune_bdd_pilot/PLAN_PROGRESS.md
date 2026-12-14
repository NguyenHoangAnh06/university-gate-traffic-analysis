# Tiến độ fine-tune CampusFlow

## Chốt đợt tối ưu micro-F1 · 11/12/2026

- E0–E6 đã thử và chấm xong. Cấu hình đã chốt đạt **84,84% micro-F1**, Precision **87,44%**, Recall **82,40%** trên **21.927 frame của 11 video**.
- E7/E8 chưa thực hiện. Người dùng xác nhận đã hết dữ liệu bổ sung và 13 clip gốc dành riêng cho test.
- [Kết quả và cấu hình](micro_f1/RESULTS.md) · [Log lượt chạy đã chốt](micro_f1/campusflow_next/run/D1_PROGRESS.md)


Cập nhật 10/12/2026 23:37:24 +07:00. Tự làm mới mỗi 30 giây khi còn tiến trình.

## B3 · CampusFlow thăm dò

Hoàn tất · 2026-12-10T18:22:23+07:00 · 11/11 clip · 21927/21927 frame đã ghi xong theo clip

[Tiến độ](b3_rlivit/campusflow_exploratory/PROGRESS.md) · [Log lỗi](b3_rlivit/campusflow_exploratory/stderr.log) · [Kết quả](b3_rlivit/campusflow_exploratory/../../CAMPUSFLOW_COMPARISON.md)

## B3 · BDD và R-LiViT

Hoàn tất · xem dev_comparison.json · 21/20 epoch · 2026-12-10T17:56:23+07:00 · Validation BDD epoch 20 · mAP50–95 33.89%

[Tiến độ](b3_rlivit/TRAIN_PROGRESS.md) · [Log lỗi](b3_rlivit/resume_stderr.log) · [Kết quả](b3_rlivit/training/dev_comparison.json)

## D1 · CampusFlow

**Hoàn tất** · 10/12/2026 12:27:33 (Việt Nam) · Đã xuất AP theo sáng/tối và toàn bộ · **21927/21927 frame**.

[Tiến độ](d1_far_crop_all11/ranked/D1_PROGRESS.md) · [Log lỗi](d1_far_crop_all11/ranked/stderr.log) · [Kết quả](d1_far_crop_all11/ranked/ap_dark.json)

## D1 · Bảng AP

Hoàn tất · xem ap_comparison.csv và operating_point_audit.json · 2026-12-10 12:27:49 +07:00

[Tiến độ](d1_far_crop_all11/ranked/FINALIZE_PROGRESS.md) · [Log lỗi](d1_far_crop_all11/ranked/finalize_stderr.log) · [Kết quả](d1_far_crop_all11/ranked/ap_comparison.csv)

## D1 · BDD tối

**Hoàn tất** · 10/12/2026 12:28:18 (Việt Nam) · Đã xuất matched_precision.json · **1024/1024 frame**.

[Tiến độ](d1_bdd_dark_external/D1_PROGRESS.md) · [Log lỗi](d1_bdd_dark_external/stderr.log) · [Kết quả](d1_bdd_dark_external/matched_precision.json)

## C2 · BDD và MIO-TCD

Hoàn tất · 6/6 epoch · 2026-12-10T12:49:28+07:00

[Tiến độ](c2_bdd_exploratory/C2_PROGRESS.md) · [Log lỗi](c2_bdd_exploratory/stderr.log) · [Kết quả](c2_bdd_exploratory/mio_tcd_comparison.json)

## C1 · BDD 640 / 960

Hoàn tất · 6/6 epoch · 2026-12-10T14:41:43+07:00

[Tiến độ](c1_b1_exploratory/C1_PROGRESS.md) · [Log lỗi](c1_b1_exploratory/../c1_b1_exploratory_logs/stderr.log) · [Kết quả](c1_b1_exploratory/eval_960_960.json)

## CampusFlow · Tối ưu micro F1

Lượt chạy trực tiếp đã đạt **84,84% micro F1** trên 21.927 frame của 11 clip có ROI. Cấu hình dùng YOLO26x 1536, ba crop 960, confidence 0,10 cho ảnh toàn cảnh, 0,50 cho crop và NMS theo lớp ở IoU 0,55. Precision 87,44%, Recall 82,40%, tốc độ 2,74 frame/giây.

- [Báo cáo kết quả và phân tích theo lớp, clip, sáng/tối](micro_f1/RESULTS.md)
- [Plan E0–E8 và các điều kiện còn mở](micro_f1/NEXT_EXECUTION_STATUS.md)
- [So sánh crop dải cố định và crop phủ ROI](micro_f1/next_e3/roi_coverage/PROGRESS.md)
- [Điều kiện dữ liệu trước khi fine-tune](micro_f1/E7_DATA_ELIGIBILITY.md)

## Các điều kiện còn mở

- B3 dùng BDD100K và R-LiViT RGB. Chấm trên camera R-LiViT giữ riêng trước khi quyết định bước tiếp theo. [Pipeline B3](b3_rlivit/PIPELINE_PROGRESS.md)
- C1 và C2 thăm dò trên BDD đã xong. Các lượt trên nhánh dữ liệu thắng phụ thuộc vào kết quả dev. [Ma trận còn lại](remaining_training_matrix.md)

