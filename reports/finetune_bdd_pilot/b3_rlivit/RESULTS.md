# B3 · BDD100K + R-LiViT RGB

B3 train đủ 20 epoch ở 640 từ YOLO26m COCO. Trong 4.096 lượt train, 1.024 lượt là ảnh RGB từ R-LiViT. Dev giữ riêng vị trí camera 1, gồm 144 frame sáng và 228 frame tối. [Cấu hình tập](materialized.json) · [Cách chia](split_lock.json)

Trên dev, mAP50–95 ban ngày của B3 đạt 37,39%, so với 26,22% của B1 và 39,35% của A0. Ở precision tham chiếu của A0, recall người nhỏ ban đêm đạt 7,39% (45/609) so với 17,57% của A0 (107/609). Recall xe máy nhỏ giữ 3,13% (1/32). B3 đạt điều kiện AP ban ngày và trượt cả hai điều kiện recall. [So sánh dev](training/dev_comparison.json)

Lượt thăm dò CampusFlow dùng checkpoint đã chấm dev. Confidence khóa ở 0,781902 cho người, 0,585005 cho xe máy và 0,25 cho các lớp còn lại. Kết quả đủ 21.927 frame:

| Nhóm | Precision micro | Recall micro | F1 micro | mAP50–95 |
|---|---:|---:|---:|---:|
| Toàn bộ | 90,38% | 13,23% | 23,08% | 26,79% |
| Sáng | 90,27% | 14,26% | 24,64% | 25,41% |
| Tối | 90,68% | 10,98% | 19,59% | 27,44% |

Ngưỡng cao đi kèm recall thấp trên CampusFlow. mAP tổng cũng thấp hơn A0 (48,74%) và D1 (50,27%). C1/C2 thăm dò trên BDD đã hoàn tất. Lượt chính thức theo nhánh dữ liệu thắng chưa được mở vì chưa có checkpoint fine-tune vượt tiêu chí. D1 dẫn về F1 trên CampusFlow, còn phép thử trên camera R-LiViT giữ riêng chưa xác nhận lợi ích recall. [Bảng đối chứng CampusFlow](../CAMPUSFLOW_COMPARISON.md)

### Chẩn đoán confidence chung 0,25

Trên cùng 21.927 frame, B3 đạt precision 76,79%, recall 39,67% và micro-F1 52,31%. F1 sáng 54,41%, F1 tối 47,48%. Ngưỡng chung phục hồi đáng kể recall nhưng F1 vẫn thấp hơn A0 và D1 trong cả hai nhóm. Đây là phép chẩn đoán, không dùng để đổi ngưỡng triển khai. [Chi tiết theo lớp và clip](../campusflow_final_predictions/b3_960_exploratory/diagnostic_conf_0.25.csv)
