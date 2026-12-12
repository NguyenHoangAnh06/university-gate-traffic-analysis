# CampusFlow demo

Chạy từ thư mục CampusFlow-MOT bằng môi trường annotation hiện có. Cần FFmpeg trong PATH và hai checkpoint COCO `yolo26m.pt`, `yolo26x.pt` ở thư mục project cấp trên.

```powershell
$python = "$env:LOCALAPPDATA/CampusFlow-Annotation/Scripts/python.exe"
& $python -m pip install -r demo/requirements.txt
& $python demo/app.py
```

Mở [dashboard local](http://127.0.0.1:8810).

Thanh điều hướng có Tổng quan, Video tracking, Đánh giá mô hình, So sánh mô hình
và Cài đặt. Trang đánh giá đọc kết quả theo lớp hoặc video từ benchmark
Reviewed25 và xuất CSV. Trang so sánh cho đổi chỉ số xếp hạng giữa bốn cấu hình
detection và bảy tracker. Cài đặt hiển thị được lưu trong trình duyệt.

Trang Đánh giá có mAP50/mAP50–95 trên các box detector cuối đã giữ lại, AP
theo lớp, mAP theo clip và FPS theo clip. FPS bước V2 bao gồm đọc ảnh, suy luận
và chấm detection. FPS tracker đo bước ghép ID từ box đã cache. Nếu có số đo
toàn pipeline, dashboard hiển thị thành một ô riêng.

- **Mở mẫu.** HUST_002 và NEU_001 dùng frame 10 FPS kèm kết quả YOLO26x V2 + BoT-SORT đã lưu. HUST_002 có sẵn vạch demo. Lần mở đầu tiên cần dựng MP4 từ ảnh benchmark.
- **Phân tích file mới.** Upload video, chọn CPU hoặc GPU. Video được chuyển về 10 FPS. CPU dùng YOLO26m 640 và GPU dùng YOLO26x 1536, đều chạy toàn ảnh. BoT-SORT ghép theo từng lớp. Các tác vụ xử lý tuần tự. Chế độ GPU sử dụng chung thiết bị với các tác vụ trên cùng máy.
- **Đếm và xem lại.** Dừng hoặc tua video, bật/tắt box và ID. Bấm Vẽ vạch đếm rồi chọn hai điểm trên hình. Đảo hướng, lọc theo lớp, chọn khoảng thống kê và tải CSV sự kiện.

Hướng 1 đi về phía vạch có số 1. Mỗi lượt cắt qua đoạn vạch hữu hạn được tính bằng điểm giữa đáy box. Đối tượng quay lại có thể tạo lượt ngược chiều. Số đếm là kết quả mô hình, cần nhãn sự kiện đã duyệt để đo sai số thực tế.

**Gộp người ngồi trên xe máy** mặc định bật. Chế độ này cần box người nằm ở vị trí phù hợp với xe và hai track có chuyển động đồng nhất qua nhiều frame. Nhiều người có thể thuộc cùng một xe. Box hợp chỉ dùng để hiển thị, còn đếm qua vạch dùng điểm đáy box xe và ID xe như trước. Phương án chưa được chấm trên nhãn rider độc lập. Tắt tùy chọn để xem và đếm trên đầu ra tracker gốc.

Lượt chạy và log `PROGRESS.md` được lưu cục bộ trong `reports/tracking/demo_runs`. Phiên dashboard hiện giữ danh sách lượt chạy trong bộ nhớ của tiến trình. Giới hạn upload là 1 GiB.
