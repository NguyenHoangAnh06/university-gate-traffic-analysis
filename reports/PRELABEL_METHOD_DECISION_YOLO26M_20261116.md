# Phương án tạo pseudo-label cho 13 video

## Quyết định

Chạy **YOLO26m pretrained + suy luận đa tỉ lệ + tracker + lọc theo độ tin cậy và tính liên tục**, sau đó đưa proposal vào CVAT để người dùng sửa. Đây là phương án mạnh có thể chạy ngay trên máy hiện tại (RTX 4050 Laptop 6 GB), không dùng 13 video test để huấn luyện hay chọn model.

YOLO26 là dòng YOLO mới nhất đã phát hành theo tài liệu Ultralytics hiện tại. YOLO26m pretrained dùng COCO, có lớp `person`, `motorcycle`, `car`, `bus`, `truck`, `bicycle`; lớp `person` không tự phân biệt người đi bộ với người đang ngồi trên xe. [YOLO26](https://docs.ultralytics.com/models/yolo26/), [YOLO26 detection](https://docs.ultralytics.com/tasks/detect/)

## Cấu hình đang chạy

- Đọc toàn bộ 13 video, tạo mốc proposal ở 10 FPS và giữ mapping chính xác về frame nguồn.
- Chạy detector trên toàn khung hình, cộng hai crop vuông chồng lấn dọc chiều dài ảnh để tăng cơ hội thấy xe xa/nhỏ. Candidate từ crop được giữ riêng trong raw output trước khi lọc.
- Chạy TrackTrack, BoT-SORT và ByteTrack trên cùng detection để so sánh. TrackTrack đang được dùng cho CVAT vì preview và số ID gợi ý ít phân mảnh hơn trong mẫu đã xem; đây chỉ là lựa chọn vận hành, chưa được xác nhận bằng ground truth. Reviewer vẫn phải sửa ID bị tách hoặc gộp sai.
- Lọc proposal: giữ track đủ quan sát và độ tin cậy theo chính sách cố định, hoặc box đơn có confidence cao; raw proposal không bị xóa. Đây là bộ lọc giảm box yếu, không phải đánh giá precision/recall.
- Nạp video gốc toàn tốc độ vào CVAT; nhập các box ở mốc 10 FPS dưới dạng track để CVAT nội suy giữa keyframe. Mọi box có trạng thái `needs_review`.
- Gán `person_candidate` cho box người để người duyệt phân biệt pedestrian/rider. Xe đạp được đánh dấu `bicycle_out_of_scope`, không ép thành xe máy.

## Model tiên tiến hơn đã cân nhắc

Meta SAM 3.1 có khả năng prompt bằng khái niệm, tìm và theo dõi đối tượng trong video; tuy nhiên checkpoint yêu cầu được cấp quyền tải trên Hugging Face, và repository yêu cầu Python 3.12+, PyTorch 2.7+ cùng CUDA 12.6+. Vì checkpoint chưa sẵn có trong môi trường hiện tại, không thể dùng ngay trong batch này. SAM 3.1 có thể được thử nghiệm sau trên một đoạn ngắn nếu checkpoint được cấp quyền; không nên thay bằng phỏng đoán rằng nó chắc chắn chính xác hơn trên cảnh giao thông xa/đông. [Repository và hướng dẫn SAM 3.1](https://github.com/facebookresearch/sam3), [bài báo SAM 3](https://arxiv.org/abs/2511.16719)

## Cách sử dụng và giới hạn

Các kết quả là **pseudo-label chưa xác minh**, không phải Gold. Người duyệt cần kiểm tra cả box thừa, box thiếu ở frame không có prediction, class pedestrian/rider, box che khuất và ID qua giao cắt. Vì vậy không thể đảm bảo chỉ cần vài chỉnh sửa trước khi xem toàn video.

13 video tiếp tục mang vai trò external-test-only. Không dùng chúng để train/fine-tune detector, chọn checkpoint, tune ngưỡng cho nghiên cứu hoặc báo cáo kết quả benchmark. CVAT chỉ là nơi review; chỉ sau khi người dùng sửa và xác nhận mới có thể đóng băng bộ nhãn Gold.
