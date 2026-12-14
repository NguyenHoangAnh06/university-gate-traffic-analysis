# Theo dõi thực hiện plan tracking

| Mục | Kết quả đã kiểm chứng | Việc còn mở |
|---|---|---|
| T0 | Khóa cache detector. Audit 66 đầu ra tuần tự/offline. Bộ chấm qua 11 fixture và 100 đối chiếu HOTA với TrackEval. | Bốn đoạn Gold đang có nhãn nháp và cần duyệt độc lập. |
| T1 | Năm baseline tuần tự, đối chứng ID mới mỗi box và TrackTrack trên 11 clip. VisDrone MOT dùng 5 chuỗi sàng lọc và 2 chuỗi xác nhận. | Thứ hạng CampusFlow hiện dựa trên pseudo-ID. |
| T2 | Quét vòng đời và confidence trên Yangon. Thử thêm bốn cặp ngưỡng BoT-SORT trên VisDrone và hai quy tắc lọc đầu ra trên CampusFlow. | Giữ ngưỡng mặc định. |
| T3 | Thử cổng khoảng cách và hướng trên Yangon. Đo cổng IoU và vận tốc trên VisDrone, rồi chuyển ngưỡng IoU đã chọn sang đủ 11 clip CampusFlow. Có audit đổi chéo ID. | Chưa xác nhận cấu hình riêng theo lớp hoặc kiểm chứng ca đổi ID bằng Gold. |
| T4 | Thử HSV và ResNet18 khi nối offline, cùng BoT-SORT ReID online trên Yangon. Có cache embedding và đối chứng cold/warm. | Encoder chuyên biệt theo lớp chưa thử. |
| T5 | Replay nối offline trên ByteTrack và BoT-SORT. Có audit hai đầu, độ phủ nhãn giữa khoảng mất dấu và ảnh đối chiếu. | Thiếu xác nhận độc lập rằng hai đầu là cùng vật qua che khuất. |
| T6 | Chấm detection F1 và HOTA sau lọc, profile CPU đủ 11 clip, xuất lại 21.927 frame khớp từng byte, có overlay ngày/đêm và bảy test đếm qua vạch. | Chưa có sự kiện đếm được duyệt. Tốc độ đầu-cuối hiện là ước tính từ thời gian từng công đoạn. |

[Kiểm thử bộ chấm](EVALUATOR_FIXTURES.json) · [Xác minh replay](REPLAY_AUDIT.json) · [Kết quả benchmark](RESULTS.md) · [Xác minh xuất JSONL](SELECTED_EXPORT_VERIFIED.json) · [Tiến độ Gold](GOLD_REVIEW.md)

BoT-SORT theo lớp, buffer 30, giữ toàn bộ box là cấu hình hiện chọn trên CampusFlow. Điểm trên 11 clip là 64,61% IDF1 và 61,40% HOTA theo pseudo-ID.
