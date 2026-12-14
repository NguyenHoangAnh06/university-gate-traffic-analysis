# Rà từng box truck trong final_v268_truck_final

Đã mở 23 bảng ảnh cắt, mỗi box trong ROI xuất hiện đúng một lần trong bảng chính. Ba agent Luna rà HUCE/HUST, NEU và VUTM_001. Người tổng hợp rà VUTM_002, kiểm tra chéo VUTM_001 và mở thêm ảnh rộng hoặc ảnh gốc cho các điểm có bất đồng. [Danh sách đủ 929 box](review_results.csv) · [Danh sách 338 box cần chú ý](review_exceptions.csv).

| Kết quả | Số box |
|---|---:|
| Không thấy lỗi rõ trong lần xem ảnh | 591 |
| Xác nhận có vấn đề cần chỉnh | 116 |
| Chưa đủ bằng chứng | 222 |
| Tổng | 929 |

Cột `box` khớp với số trên ảnh. `index` là vị trí bắt đầu từ 0 trong danh sách detection của dòng ROI JSONL theo video và frame. `pass` nghĩa là không thấy lỗi rõ trên ảnh đã xem, `issue` là xác nhận vấn đề, còn `uncertain` là cần thêm hình hoặc xác nhận cách phân lớp. Các vấn đề đã xác nhận gồm 64 box trên vật cố định hoặc xe buýt, kể cả box trùng của xe buýt, 35 box có lỗi hoặc thiếu track ID đã xác minh theo chuỗi và 17 box sai biên nhìn thấy.

- NEU_001 có cụm mái cố định dưới góc trái và các lượt xe buýt xanh. Box 277 bám mái cố định, dù xe buýt xuất hiện ở vị trí khác trong cùng frame. Chuỗi xe chở hàng thùng lồng bị thiếu ID ở nhiều frame và đổi từ 418 sang 478. [Toàn cảnh NEU_001](neu_001_context.jpg) · [Chuỗi xe thùng lồng](neu_cargo_followup.jpg).
- Kiểm tra ảnh lớn của NEU_001 ID 460 cho thấy các mảng hông đục và ánh đèn mạnh. Chưa có đủ bằng chứng để kết luận đây là van chở khách. [Ảnh hông xe](neu_vehicle_types.jpg).
- HUCE_002 có box van đỏ cắt phần đầu hoặc đuôi xe. Chữ XE TRUNG CHUYEN và cửa kính hông khiến lớp truck cần được xác nhận thêm. HUCE_003 có nhiều box cắt cabin xe tải xanh. [Ảnh đối chiếu HUCE/HUST](huce_hust_followup.jpg) · [Xe tải xanh HUCE_003](huce_003_01.jpg).
- VUTM_001 thiếu ID ở một số frame van trắng tiếp tục từ ID 608 và 484. VUTM_002 có một điểm tương tự trước ID 460. [Chuỗi ảnh VUTM](vutm_followup.jpg).

Lần này chỉ rà soát các box truck hiện có trong ROI và ghi kết quả, chưa sửa bộ nhãn và chưa kiểm kê xe tải bị bỏ sót.
