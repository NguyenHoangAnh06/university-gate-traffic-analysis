# CampusFlow demo

Dùng Python 3.11 và FFmpeg có libx264 trong PATH. Chạy từ gốc repository.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r demo/requirements.txt
ffmpeg -version
.\.venv\Scripts\python.exe demo/app.py --port 8810
```

Trên Linux hoặc macOS dùng `python3.11` và `.venv/bin/python`. Nếu dùng GPU, cài PyTorch tương thích CUDA trước khi cài requirements.

- Bảng đánh giá và so sánh trường dùng báo cáo kèm theo Git.
- Video cá nhân cần `yolo26m.pt` (CPU) hoặc `yolo26x.pt` (GPU) đặt ở thư mục cha của repository, cùng cấp với CampusFlow-MOT. Vào Video tracking, tải clip và chọn Phân tích video.
- Phát mẫu cần bổ sung ảnh JPEG 10 FPS theo mẫu `data/final_v268_truck_bus_reviewed_25/frames/huce_001/000000.jpg` và các frame liên tiếp. Danh sách mẫu chỉ hiện clip có ảnh và kết quả BoT-SORT. Git không kèm ảnh nguồn, video hay trọng số.

Mở Điều phối cổng trường để xem đoạn đông nhất. Phân tích giao thông hiển thị bản đồ nhiệt và hướng di chuyển. So sánh các trường dùng số lượt qua vạch theo lớp. Vạch mẫu được nội suy giữa các mốc cách nhau 20 frame ở HUCE và 100 frame ở các trường khác. Dùng ô chọn mốc dưới video để kiểm tra.

Để tính lại từ đủ 11 bộ frame, bổ sung `data/final_v268_truck_bus_reviewed_25/roi_config.json` cho VUTM. Chạy lần lượt `python demo/register_gate_lines.py` và `python demo/build_gate_counts.py` trong môi trường đã cài. Hai lệnh ghi lại vạch và số liệu tổng hợp.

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
