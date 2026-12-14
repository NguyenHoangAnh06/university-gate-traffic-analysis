# Sửa sau lần rà độc lập từng box truck

Bản nguồn: `data/final_v268_truck_box_checked`. Bản xuất: `data/final_v268_truck_rechecked`.

- Sửa tọa độ 30 box theo ảnh gốc ở HUCE_002, HUCE_003 và NEU_003. [Ảnh đối chiếu trang 1](checked_box_1.jpg), [trang 2](checked_box_2.jpg). Đỏ là tọa độ cũ, xanh là tọa độ mới.
- Gắn 13 box của xe ba bánh có mui NEU_002 vào ID mới 105732, được kiểm tra chưa dùng trong toàn bộ JSONL của video. Gắn box VUTM_002 frame 1689 vào ID 334 theo xe tiếp tục ở frame 1690. [Ảnh các box được gắn ID](checked_id_1.jpg).
- Giữ hai box NEU_003 ở frame 769 và 772. Xem ảnh gốc cho thấy biên hiện tại đã bao phần thùng xe nhìn thấy được. [Lý do theo số box](retained_boxes.json).

[Kế hoạch 44 sửa đổi](fixes.json) dùng số box từ [bảng rà độc lập](../review_results.csv). Nhật ký trong bản xuất lưu nhãn trước và sau cho từng thao tác. Các trường hợp thiếu căn cứ về lớp vẫn được giữ lại.
