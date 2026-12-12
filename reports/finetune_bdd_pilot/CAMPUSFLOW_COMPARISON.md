# So sánh các nhánh trên CampusFlow

A0 là YOLO26m gốc. B1 dùng BDD100K, B2 dùng BDD100K + VisDrone và D1 dùng A0 thêm crop.
Cùng 11 video, 21.927 frame có ROI, nhãn reviewed25 và năm lớp. F1 dùng ngưỡng đã khóa của từng model. B3 dùng BDD100K + R-LiViT RGB và là lượt thăm dò sau khi chưa đạt tiêu chí dev.

| Nhóm | Model | Precision | Recall | F1 | mAP50–95 |
|---|---|---:|---:|---:|---:|
| Toàn bộ | A0 | 91,12% | 47,33% | 62,30% | 48,74% |
| Toàn bộ | B1 | 72,95% | 14,00% | 23,50% | 17,05% |
| Toàn bộ | B2 | 82,57% | 34,05% | 48,22% | 28,02% |
| Toàn bộ | B3 | 90,38% | 13,23% | 23,08% | 26,79% |
| Toàn bộ | D1 | 90,46% | 56,67% | 69,68% | 50,27% |
| Sáng | A0 | 90,92% | 52,25% | 66,37% | 50,14% |
| Sáng | B1 | 72,10% | 14,73% | 24,46% | 15,15% |
| Sáng | B2 | 82,18% | 35,21% | 49,29% | 31,35% |
| Sáng | B3 | 90,27% | 14,26% | 24,64% | 25,41% |
| Sáng | D1 | 90,46% | 59,69% | 71,92% | 51,11% |
| Tối | A0 | 91,74% | 36,67% | 52,40% | 44,47% |
| Tối | B1 | 75,24% | 12,42% | 21,32% | 19,97% |
| Tối | B2 | 83,53% | 31,55% | 45,80% | 25,48% |
| Tối | B3 | 90,68% | 10,98% | 19,59% | 27,44% |
| Tối | D1 | 90,45% | 50,12% | 64,50% | 47,28% |

Tốc độ từ đọc ảnh đến serialize box: A0 11,74 FPS, D1 5,97 FPS trên 528 frame mỗi model.

[CSV đầy đủ](campusflow_experiments.csv) · [Phân tích D1](d1_far_crop_all11/RESULTS.md) · [Tiến độ plan](PLAN_PROGRESS.md)
