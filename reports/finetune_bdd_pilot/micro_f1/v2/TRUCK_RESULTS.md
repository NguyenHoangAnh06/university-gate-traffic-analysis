# Tối ưu F1 xe tải trên YOLO26x V2

Ngưỡng riêng **0,60 cho xe tải** là cấu hình có điểm xe tải cao nhất trong các lượt so sánh. Trên cùng 21.927 frame của 11 clip, F1 xe tải tăng **6,59 điểm phần trăm** tại IoU 0,50 và micro-F1 năm lớp tăng **0,065 điểm**. Ngưỡng được chọn trên dev ngoài CampusFlow. Các ngưỡng được chọn qua từng lượt giữ riêng nhóm dev dao động mạnh, nên kết quả vẫn giới hạn ở benchmark hiện có. [Dev khóa ngưỡng](truck_threshold_frozen.json) · [Điểm từng clip](truck_threshold_campusflow.json)

| Chỉ số | V2, xe tải 0,25 | V2, xe tải 0,60 |
| --- | ---: | ---: |
| F1 xe tải | 23,242% | 29,833% |
| Precision xe tải | 14,363% | 22,306% |
| Recall xe tải | 60,874% | 45,027% |
| TP / FP / FN xe tải | 557 / 3.321 / 358 | 412 / 1.435 / 503 |
| Micro-F1 năm lớp | 84,969% | 85,034% |

Cấu hình 0,60 giảm 1.886 FP xe tải và làm mất 145 TP. Các lớp còn lại giữ nguyên. Micro-F1 được tính bằng cách thay đúng số TP, FP, FN xe tải vào tổng V2.

## Đối chứng

- Cạnh tranh với dự đoán ô tô và buýt theo IoU và confidence đạt 29,705% F1 xe tải. [Kết quả](truck_cross_class_campusflow.json)
- Khôi phục hộp yếu bằng hai frame liền kề đạt 29,330%, thêm 8 TP và 94 FP so với ngưỡng 0,60. [Kết quả](truck_temporal_campusflow.json)
- Logistic và HistGradientBoosting dựa trên hình dạng và dự đoán cạnh tranh đều giảm điểm ở BDD Dark. [Kết quả](truck_learned_dev.json)
- Crop xe tải YOLO26x và bổ sung từ YOLO26l, D-FINE không cải thiện ổn định trên dev giữ riêng. [Crop](truck_crop_dev_results.json) · [Detector bổ sung](truck_secondary_detector_dev.json)
- Bộ xác nhận ảnh crop dùng ResNet18 đóng băng và Logistic, học với 8.193 crop BDD100K và đạt 74,49% accuracy trên 1.509 crop validation. Khi dùng với YOLO, ba nhóm giữ ngưỡng 0,60. Nhóm còn lại mất thêm 22 hộp đúng và chỉ giảm 1 FP so với mốc 0,60. [Kết quả](truck_visual_dev_results.json)

## Chạy lại cấu hình

Quét chung 150 cặp confidence 0,25–0,95 bước 0,05 và NMS IoU 0,10–0,55 bước 0,05 trên dev chọn 0,60 / 0,55. Quét tiếp confidence với bước 0,01 tại NMS 0,55 chọn 0,59 trên dev. Lượt chấm CampusFlow cho 0,59 đạt 29,416% F1 xe tải, thêm 6 TP và 74 FP so với 0,60. Kết quả giữ cấu hình 0,60 / 0,55. NMS trong phép thử chỉ lọc thêm trên hộp V2 đã lưu. [Quét chung](truck_joint_nms_frozen.json) · [Quét mịn](truck_fine_confidence_frozen.json) · [Chấm lại ở 0,59](truck_fine_confidence_campusflow.json)

Từ thư mục CampusFlow-MOT, thêm `--truck-confidence .60` vào lệnh V2 đã khóa và dùng thư mục đầu ra mới. Có thể tái lập con số trên dự đoán V2 đã lưu bằng `scripts/probe_campusflow_truck.py`. [Cấu hình nền](campusflow_context_run/frozen_config.json)
