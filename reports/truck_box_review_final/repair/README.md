# Sửa lỗi sau lần rà từng box truck

Nguồn: `data/final_v268_truck_final`. Bản đã sửa: `data/final_v268_truck_box_checked`. Đã xử lý toàn bộ 116 box có kết luận `issue` trong [lần rà từng box](../review_results.csv). Mỗi thao tác trong [kế hoạch theo số box](fixes.json) được ghi kèm nhãn trước và sau tại `label_changes.jsonl` trong bản mới.

| Xử lý | Số box | Ảnh đối chiếu |
|---|---:|---|
| Xóa box bám vật cố định hoặc trùng box xe buýt | 45 | [Trang 1](check_remove_1.jpg), [trang 2](check_remove_2.jpg) |
| Đổi `truck` thành `bus` | 19 | [Đối chiếu đổi lớp](check_class_1.jpg) |
| Gắn lại ID hoặc gộp ID của cùng phương tiện | 35 | [Trang 1](check_id_1.jpg), [trang 2](check_id_2.jpg) |
| Vẽ lại tọa độ theo ảnh gốc | 17 | [Trang 1](check_box_1.jpg), [trang 2](check_box_2.jpg) |

Viền đỏ chỉ vị trí box cũ ở các ảnh xóa hoặc vẽ lại. Viền xanh chỉ box giữ trong bản xuất và tọa độ mới ở các ảnh vẽ lại. Kết quả giữ lại các trường hợp chưa đủ bằng chứng về lớp xe. Ví dụ, chuỗi van đỏ HUCE_002 đã sửa tọa độ, còn phân lớp van vẫn cần xác nhận công năng. Lần sửa này áp dụng cho các box hiện có trong ROI.

Kiểm tra sau khi xuất xác nhận đủ 116 thao tác trên 108 frame. ROI có 865 box truck trên 788 frame, trong đó 79 box chưa có ID và 22 cặp video/ID. Đã đối chiếu full JSONL với bản nguồn và nhật ký trên 21.927 frame, toàn bộ 828.818 dòng MOT với ROI JSONL, và YOLO ở cả 108 frame có sửa. Đã đọc lại tất cả bảy bảng ảnh sửa. 222 box được đánh dấu chưa đủ bằng chứng trong lần rà trước vẫn còn trong bộ nhãn.
