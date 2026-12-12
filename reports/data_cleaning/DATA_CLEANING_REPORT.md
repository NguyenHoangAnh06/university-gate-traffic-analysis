# P03 – Data Cleaning

**Trạng thái: `COMPLETED`.** P03 và P04 đạt tiêu chí nghiệm thu, bản dữ liệu đã khóa để chuyển sang P05. [Kết quả kiểm thử](DATA_VALIDATION_REPORT.md)

## Quyết định và tác động

| ID | Kết quả |
|---|---|
| D01 | Tách 137 ảnh BDD100K thiếu bản ghi GT khỏi supervised train. Chúng có trạng thái `missing_gt` và không tạo mẫu âm. VisDrone không thiếu file GT trong train. Kiểm tra nguồn không phát hiện thêm ảnh hoặc tệp GT hỏng. |
| D02 | Giữ quyết định loại `abd2da13-659c6ce9` ở BDD train (7 box) và `0000331_00601_d_0000844` ở VisDrone train (44 box). Cách ly phòng ngừa thêm 424 ảnh BDD và 7 ảnh VisDrone có ứng viên gần trùng với split đánh giá, cộng 1 ảnh VisDrone `0000331_00601_d_0000827` nghi cùng nguồn cảnh. Các liên kết này vẫn mang phân loại `unresolved`. Sáu liên kết DET–MOT chỉ ghi nhận nguồn. |
| D03 | Giữ hai đại diện đã duyệt `559b242e-90cd7279` (BDD) và `9999950_00000_d_10000080` (VisDrone). Cách ly cả hai bản trùng SHA-256 `0000239_06450_d_0000017` và `0000239_06950_d_0000018` vì khác GT và vùng Ignore, tổng cộng 63 box đích hợp lệ ở hai bản. Giữ các ứng viên trùng gần nội bộ train và membership của các split đánh giá. |
| D04 | Tiếp tục cách ly ảnh VisDrone `9999985_00000_d_0000020`, có 17 box hợp lệ và một box car suy biến ở dòng 12. Hai ảnh `0000293_03401_d_0000939` và `9999999_00590_d_0000267` vẫn vào train. Hình học Ignore ở dòng 130 và 89 tương ứng được vô hiệu hóa, dữ liệu nguồn và GT hợp lệ được giữ. |
| D05–D06 | Giữ metadata toàn bộ Ignore ID 0 và metadata riêng ID 11, kể cả ở ảnh cách ly. |
| D07–D10 | Giữ mapping năm lớp, phân bố tự nhiên, danh sách ảnh và GT đánh giá chính thức. Khóa SHA-256 của dữ liệu gốc trước/sau. Chỉ cập nhật dữ liệu dẫn xuất và báo cáo. |

Ảnh nghi gần trùng được xác định từ các cặp dHash khoảng cách Hamming ≤3 đã có trong audit, nối một ảnh train với một ảnh Validation/Test của hai bộ DET. Đếm mỗi ảnh train một lần. Mỗi nhóm cách ly được tính tác động cộng dồn trước khi lưu manifest. Chi tiết theo nhóm nằm trong trường `closure`. [Thống kê kiểm soát](statistics/summary.json) · [Quyết định](decision_log.csv) · [Ảnh bị loại](excluded_images.csv) · [Ảnh cách ly](quarantined_images.csv) · [Danh sách cặp](leakage_cases.csv)

## Bảng nghiệm thu dữ liệu train

Mẫu số là train gốc, gồm các loại trừ từ lần trước. Box trong bảng là box mục tiêu hợp lệ thuộc năm lớp. Vật thể nhỏ dùng diện tích box dưới 32² pixel² ở độ phân giải nguồn.

| Tiêu chí | BDD100K-DET | VisDrone2019-DET |
|---|---:|---:|
| Số ảnh train ban đầu | 70.000 | 6.471 |
| Số ảnh train cuối cùng | 69.437 | 6.458 |
| Số ảnh ngoài train cuối, gồm loại và cách ly | 563 | 13 |
| Tỷ lệ ảnh ngoài train cuối | 0,804% | 0,201% |
| Box mục tiêu hợp lệ ban đầu | 849.205 | 272.651 |
| Box mục tiêu hợp lệ cuối cùng | 844.884 | 272.343 |
| Tỷ lệ box mục tiêu hợp lệ không còn trong train | 4.321 (0,509%) | 308 (0,113%) |
| Tổng dòng bbox nguồn trước → sau | 1.286.871 → 1.280.872 | 353.550 → 353.127 |
| Ảnh âm đủ điều kiện cuối cùng | 461 | 2 |
| Mất box pedestrian | 219 (0,240%) | 94 (0,118%) |
| Mất box motorcycle | 9 (0,300%) | 19 (0,064%) |
| Mất box car | 3.981 (0,558%) | 184 (0,127%) |
| Mất box bus | 29 (0,248%) | 1 (0,017%) |
| Mất box truck | 83 (0,277%) | 10 (0,078%) |
| Mất box vật thể nhỏ | 1.871 (0,516%) | 197 (0,121%) |
| Kết quả kiểm thử | PASS | PASS |
| Rủi ro tồn đọng | Trùng gần nội bộ, sai/thiếu nhãn chưa xác minh, trùng xuyên split ngoài khả năng phát hiện | Cùng các rủi ro trên và vùng Ignore có thể chứa vật thể chưa được gán nhãn |
| Trạng thái nghiệm thu | COMPLETED | COMPLETED |

Các ngưỡng 1% đều đạt. Tỷ lệ này đo mức mất dữ liệu, còn tác động đến chất lượng mô hình sẽ được đánh giá thực nghiệm. VisDrone train có thêm một dòng car suy biến ngoài 272.651 box hợp lệ ban đầu. [Từng dataset/split](statistics/split_summary.csv) · [Từng lớp](statistics/class_distribution.csv) · [Kết quả kiểm thử](DATA_VALIDATION_REPORT.md)

## Rủi ro tồn đọng đã chấp nhận

Giữ 5.768 dòng review. Trong đó 3.527 dòng ghi nhận nghi vấn được chấp nhận, 2.237 dòng liên kết ghi nhận cách ly phòng ngừa, một dòng cho cặp trùng có GT mâu thuẫn và ba dòng hình học suy biến đã xử lý. Một ảnh có thể xuất hiện trong nhiều dòng. Các nghi vấn ảnh gần trùng nội bộ, sai hoặc thiếu nhãn, IoU cao và trùng tọa độ được lưu làm hạn chế. Box nhỏ, hình dạng bất thường, che khuất và truncation được giữ khi hình học hợp lệ. Việc cách ly phòng ngừa không xác nhận trùng ảnh hoặc nguồn cảnh. Khả năng còn leakage ngoài các tín hiệu audit đã có vẫn tồn tại. [Review queue](review_queue.csv) · [Ảnh đối chiếu cặp GT mâu thuẫn](visualizations/train_duplicate_2.jpg) · [Ba vị trí suy biến](visualizations/invalid_geometry_locations.jpg)
