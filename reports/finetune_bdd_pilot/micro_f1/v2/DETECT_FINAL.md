# Cấu hình detect đã chốt

YOLO26x V2 kết hợp lọc góc ảnh và chấm confidence xe tải theo lượt. Chấm trên 11 clip, 21.927 frame, nhãn reviewed25 trong ROI, IoU 0,50. Điểm là kết quả thăm dò vì luật lọc góc xuất phát từ lỗi quan sát trên benchmark CampusFlow.

| Nhóm | Precision | Recall | F1 | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Micro gộp | 88,255% | 82,098% | 85,065% | 940.813 | 125.206 | 205.145 |
| Người | 88,885% | 81,512% | 85,039% | 541.218 | 67.677 | 122.757 |
| Xe máy | 87,603% | 82,400% | 84,922% | 362.643 | 51.318 | 77.458 |
| Ô tô | 87,066% | 89,229% | 88,134% | 35.703 | 5.304 | 4.310 |
| Xe buýt | 70,408% | 94,025% | 80,521% | 897 | 377 | 57 |
| Xe tải | 39,909% | 38,470% | 39,176% | 352 | 530 | 563 |
| Sáng | 88,963% | 83,869% | 86,341% | 657.501 | 81.570 | 126.463 |
| Tối | 86,654% | 78,264% | 82,246% | 283.312 | 43.636 | 78.682 |

Macro-F1 năm lớp đạt **75,558%**. Xe đạp được bỏ qua khi chấm.

## Theo clip

| Nhóm | Precision | Recall | F1 | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HUST_001 | 88,442% | 79,711% | 83,850% | 74.484 | 9.734 | 18.959 |
| HUST_002 | 88,979% | 82,830% | 85,794% | 26.489 | 3.281 | 5.491 |
| HUST_003 | 87,901% | 88,241% | 88,071% | 42.924 | 5.908 | 5.720 |
| NEU_001 | 88,111% | 75,898% | 81,550% | 144.113 | 19.446 | 45.764 |
| NEU_002 | 92,516% | 85,665% | 88,959% | 120.764 | 9.769 | 20.209 |
| NEU_003 | 91,533% | 85,836% | 88,593% | 116.098 | 10.740 | 19.158 |
| HUCE_001 | 81,741% | 82,257% | 81,998% | 64.715 | 14.456 | 13.959 |
| HUCE_002 | 84,213% | 76,805% | 80,339% | 95.045 | 17.817 | 28.703 |
| HUCE_003 | 80,907% | 75,944% | 78,347% | 67.099 | 15.835 | 21.254 |
| VUTM_001 | 90,151% | 87,402% | 88,755% | 115.148 | 12.580 | 16.598 |
| VUTM_002 | 92,912% | 88,795% | 90,807% | 73.934 | 5.640 | 9.330 |

## Cách tái lập

Dùng YOLO26x V2 với cấu hình đã khóa. Từ hộp xe tải confidence 0,25, liên kết các hộp qua tối đa hai bước frame khi IoU từ 0,30. Điểm hộp là 75% confidence gốc và 25% trung vị confidence của lượt, với ngưỡng giữ 0,70. Lọc hộp chạm hai mép trong 4 px nếu có ít nhất 20 frame cùng góc đạt IoU 0,70 và khoảng cách đầu cuối ít nhất 100 frame. Hậu xử lý chạy offline trên đầu ra V2 đã lưu.

Tái lập đối chứng bằng scripts/probe_campusflow_truck_track_score.py. Chưa đo mAP, IDF1 hoặc tốc độ end-to-end của tổ hợp. Tốc độ 1,99 FPS là của V2 trước hậu xử lý bổ sung.

[Số liệu JSON](DETECT_FINAL.json) · [Đối chứng xe tải](truck_track_score_campusflow.json) · [Cấu hình V2](campusflow_context_run/frozen_config.json)
