# Kiểm tra trực quan track ngắn

Mẫu gồm sáu track dài 1–5 frame, bốc hai track từ mỗi clip HUST_001, NEU_001, HUCE_002 với seed 2026. Các ứng viên có IoU dưới 0,50 với mọi box cùng lớp ở từng quan sát. Ảnh giữa có box, hai ảnh cạnh cách hai frame.

- HUST_001 ID 1016 có người đi xe bị nhòe. ID 23 có phương tiện lớn sau biển báo, chưa xác nhận lớp bus từ ảnh cắt.
- NEU_001 ID 8503 là vùng sát mép ảnh bị nhòe mạnh. ID 8951 có xe máy trắng thật, nhưng box chỉ ôm một phần xe.
- HUCE_002 ID 5344 ôm một phần vật thể ở rìa ảnh, không đủ bằng chứng lớp xe máy. ID 13107 có người đội mũ bảo hiểm thật, phần lớn thân bị xe phía trước che.

[Ảnh đối chiếu](short_tracks_audit_sample.jpg) · [Danh sách mẫu](short_tracks_audit_sample.csv)
