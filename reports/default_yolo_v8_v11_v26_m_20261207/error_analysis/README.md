# Đọc báo cáo lỗi detect

Đối chiếu ba model với pseudo-label V268 trong ROI. Ghép box cùng lớp, mỗi box tham chiếu được ghép tối đa một lần, theo confidence giảm dần, tại confidence ≥ 0,25 và IoU ≥ 0,50.

| File | Nội dung |
|---|---|
| misses_by_size_and_lighting.csv | Tỷ lệ bỏ sót theo kích thước, lớp và nhóm ánh sáng. Có dòng riêng cho NEU_001. |
| reference_errors.csv | Số box tham chiếu theo từng video và nhóm lỗi. |
| unmatched_predictions.csv | Box dự đoán không ghép được, gồm box trùng, nhầm lớp, lệch và thiếu box tham chiếu phù hợp. |
| class_confusions.csv | Hướng nhầm lớp từ lớp V268 sang lớp dự đoán. |
| miss_run_counts.csv | Phân bố độ dài các đoạn bỏ sót liên tiếp theo track ID V268. |
| miss_runs_at_least_1s.csv | Đoạn từ 10 frame trở lên, kèm video, track ID và frame đầu/cuối. |
| examples.csv và examples/ | Ảnh mẫu NEU_001, box xanh là V268, cam là YOLO. Frame bắt đầu từ 0. |

Nhóm tối/chạng vạng gồm HUST_001, NEU_001 và HUCE_001, xác định từ ảnh đầu, giữa và cuối clip. Tám video còn lại thuộc nhóm sáng. Kích thước dựa trên diện tích box ở độ phân giải gốc: nhỏ dưới 32² px², vừa từ 32² đến dưới 96² px², lớn từ 96² px².

Mỗi box tham chiếu bị bỏ sót được gán một lý do theo thứ tự: có box cùng lớp đạt IoU nhưng đã ghép với nhãn khác, có box cùng lớp đạt IoU nhưng dưới ngưỡng điểm, có box sai lớp đạt IoU, có box cùng lớp với IoU từ 0,10 đến dưới 0,50, hoặc không có ứng viên phù hợp theo các điều kiện trên. Đây là quy tắc chẩn đoán trên dự đoán đã lưu từ confidence 0,001, với giới hạn 300 box/frame trước lọc ROI. Bảng nhầm lớp và bảng box dự đoán không ghép được phân tích từ hai phía, nên không cộng các cột giữa hai bảng để suy ra tổng lỗi.

Đoạn bỏ sót gồm các frame liền nhau mà V268 có cùng track ID và model không ghép được box. Các frame không có nhãn hoặc track ID không được tính. Thời lượng tính trên bộ frame 10 FPS.
