# Hiệu chỉnh sau lần kiểm tra lại

Nguồn: `data/final_v268_truck_reviewed`. Bản mới: `data/final_v268_truck_final`. Danh sách 63 thao tác theo frame nằm trong [final_fixes.json](final_fixes.json). Mỗi thao tác ghi lý do và được lưu kèm giá trị trước/sau trong `label_changes.jsonl` của bản mới.

- Xóa 6 box sai xác nhận trong lần kiểm tra trước.
- HUST_001: xóa vật cố định tại 1583 và 1700, đổi lớp sang bus tại 1695. [Ảnh các frame liền kề](hust_001_last_three.jpg).
- HUCE_002: giữ một box và một ID cho van đỏ trong 25 frame 334–358. Gộp hai hoặc ba box thành một ở 10 frame. Giữ lớp hiện có vì ảnh không xác định chắc chắn cấu hình khoang sau. [Toàn bộ chuỗi van đỏ](huce_002_red_van.jpg).
- HUCE_003: bỏ bốn box trùng trên xe tải xanh ID 58, mở rộng hai box để bao phần cabin nhìn thấy, và gắn lại ID ở frame 1228. NEU_003: bỏ năm box phụ ở các frame đã có box ID 34, và nối lại ID tại frame 838. [Ảnh đối chiếu 1](sequence_1.jpg), [ảnh đối chiếu 2](sequence_2.jpg).

Các box sát rìa rất nhỏ, xe bị che hoặc trường hợp chưa phân biệt được van hàng và van chở khách vẫn cần thêm bằng chứng. Các sửa đổi trên tập trung vào nhãn hiện có trong ROI.

Bản xuất cuối có 929 box truck trên 844 frame trong ROI, gồm 756 box có ID, 173 box không ID và 24 cặp video/ID. 63 thao tác ảnh hưởng 44 frame. Đã đối chiếu toàn bộ full JSONL qua nhật ký sửa, toàn bộ MOT với ROI JSONL, toàn bộ file YOLO của các frame có sửa, và kiểm tra ảnh phủ 12 box đổi tọa độ. [Ảnh sau khi sửa tọa độ](corrected_boxes.jpg).
