# Data Quality Audit — BDD100K, VisDrone2019 và MOT20

Ngày 24/11/2026 · Phạm vi dataset cục bộ, Object Detection năm lớp

**Đề xuất dùng BDD100K DET + VisDrone2019 DET sau khi xử lý các vấn đề đã xác nhận.** Giữ MOT20 cho pedestrian riêng. BDD100K có một cặp JPEG giống từng byte ở train và test. VisDrone có một cặp ảnh gần trùng ở DET train và test-challenge, cùng sáu nguồn cảnh xuyên split khi xét cả DET và MOT. Các vấn đề này cần được giải quyết trước khi dùng split tương ứng để so sánh SSD, RetinaNet, Faster R-CNN, FCOS và YOLO. [Danh sách cặp](issues/similarity_review_pairs.csv) · [Ảnh đối chiếu](visualizations/similarity_review_04.jpg)

## Bảng kết luận

| Tiêu chí | BDD100K | VisDrone2019 | MOT20 |
| --- | --- | --- | --- |
| Tính toàn vẹn | 497.688 JPEG DET/MOT đọc được. DET train thiếu 137 record, đã có trong ZIP mirror. | 43.891 JPEG DET/MOT đọc được. 8.629 TXT DET và 80 TXT MOT khớp ZIP và đối ứng ảnh/frame. | 13.410 JPEG đọc được, đủ 8 sequence, khớp seqinfo và số công bố. |
| Bounding box | DET 0 cạnh không dương, 1 dòng trùng tọa độ, 15 cặp IoU ≥0,95. MOT có 1 cạnh 0 và 79 vượt biên một phần. | DET 3 cạnh 0, trong đó 1 car hoạt động, 11 dòng trùng tọa độ và 29 cặp IoU ≥0,95. | GT 0 cạnh không dương/vượt biên sau áp dụng quy ước gốc 1. Có 26 cặp IoU ≥0,95. |
| Class label | DET đủ năm lớp, dùng tên gốc `person`, `motor`. | DET đủ năm lớp, phân biệt `pedestrian` với `people`, `car` với `van`. | Chỉ pedestrian có nhãn dương. Bốn lớp xe vắng mặt trong GT cục bộ. |
| Annotation completeness | Xác nhận xe hiện rõ trong ảnh thiếu record. Trong mẫu có GT, một ca nghi nhầm bus/toa đường sắt. | Có xe nhìn rõ trong vùng ignore theo chính sách, một ca nghi vấn xe nhỏ ngoài ignore và một hộp car suy biến đã xác nhận. | 92 mẫu train và 8 test. Chưa xác nhận xe thuộc bốn lớp đích bị bỏ sót trong mẫu. GT test giữ kín, phạm vi đánh nhãn chủ yếu là pedestrian. |
| Ignore region | JSON DET legacy có occlusion/truncation, chưa thấy vùng ignore riêng. MOT có crowd. | 14.200 dòng ignore/others trong DET có GT. Cần giữ hiệu lực ở loss và đánh giá. | 202.306 dòng phụ mark 0, gồm static person, occluder, crowd và non-motorized vehicle. |
| Class imbalance | Car/motorcycle khoảng 238× ở DET train. | Car/bus khoảng 24,45×, nhiều hộp nhỏ. | 1.134.614 hộp dương pedestrian và 0 cho mỗi lớp xe. |
| Data Leakage | 1 cặp train/test trùng SHA-256, xác nhận từ hai ZIP. DET/MOT có 2.000 ID video trùng cùng split. | 1 cặp gần trùng DET train/test-challenge. Sáu nguồn cảnh DET/MOT qua split đã xác nhận. | 0 trùng byte. Có cảnh/góc camera tương đồng qua train/test, và frame liền kề tương đồng rất cao. |
| Giấy phép | Giấy phép dữ liệu Berkeley cho nghiên cứu/giáo dục/phi lợi nhuận theo điều khoản nguồn. | Phạm vi học thuật/công bố có bằng chứng. Điều khoản phân phối lại đúng archive 2019 chưa xác minh đầy đủ. | CC BY-NC-SA 3.0 từ nhà phát hành. |
| Chất lượng dataset | **CONDITIONAL PASS** | **CONDITIONAL PASS** | **PASS** cho nhiệm vụ pedestrian |
| Phù hợp Detection 5 lớp | **CONDITIONAL PASS** | **CONDITIONAL PASS** | **FAIL** cho sử dụng trực tiếp |
| Khuyến nghị sử dụng | DET là nguồn chính sau xử lý record thiếu và leakage. | DET là nguồn chính sau xử lý ignore, hộp suy biến và leakage. | Dùng riêng cho pedestrian với quy tắc lớp phụ và kiểm soát nhóm camera. |

[Báo cáo BDD100K](BDD100K_AUDIT.md) · [Báo cáo VisDrone2019](VISDRONE2019_AUDIT.md) · [Báo cáo MOT20](MOT20_AUDIT.md)

## Phân bố train và ánh xạ lớp

Số dòng GT của lớp đích sau lọc cờ ignore theo schema. Các số vẫn bao gồm hộp chưa qua xử lý hình học, ví dụ một car cạnh 0 của VisDrone. BDD/MOT và VisDrone/MOT được thống kê riêng.

| ID dự án và lớp | BDD100K DET | VisDrone2019 DET | MOT20 |
| --- | ---: | ---: | ---: |
| 0 pedestrian | 91.349 | 79.337 | 1.134.614 |
| 1 motorcycle | 3.002 | 29.647 | 0 |
| 2 car | 713.211 | 144.867 | 0 |
| 3 bus | 11.672 | 5.926 | 0 |
| 4 truck | 29.971 | 12.875 | 0 |

![So sánh số hộp theo lớp và nhóm kích thước theo split train](visualizations/train_distributions.png)

Chiều rộng/cao tính theo pixel gốc. Hộp nhỏ có diện tích <32², trung bình từ 32² đến dưới 96², lớn từ 96² px². Biểu đồ kích thước dùng mọi hộp có cạnh dương đang được tính trong từng schema. [Biểu đồ chiều rộng, chiều cao, diện tích và tỷ lệ khung hộp](visualizations/train_box_geometry.png) · [Bảng toàn bộ lớp và số ảnh chứa lớp](statistics/class_counts.csv) · [Bảng split, độ phân giải và mật độ](statistics/split_summary.csv)

## Các quyết định cần chốt trước khi xử lý

1. **Bảo vệ tập đánh giá.** BDD có ảnh byte trùng train/test trong mirror. VisDrone có ảnh gần trùng DET train/test-challenge và nguồn cảnh giao nhau giữa DET/MOT. Giữ split công bố trong báo cáo benchmark, đồng thời đánh dấu các nhóm lặp và thống nhất tập đánh giá độc lập trước khi tạo bản dẫn xuất. Khi xem xét frame tracking, khóa nhóm theo video/nguồn cảnh và camera.
2. **Xử lý nhãn thiếu và ignore.** 137 ảnh BDD train thiếu bản ghi cần được xem là chưa gán nhãn. Với VisDrone và MOT20, cần giữ vùng ignore cũng như lớp phụ và xác minh chúng được dùng đúng ở gán mẫu, loss và đánh giá. Nếu dùng định dạng YOLO chuẩn, cần chính sách riêng để vùng này không trở thành negative do mất metadata.
3. **Chốt ngữ nghĩa năm lớp.** Chuẩn hóa `person` → `pedestrian` và `motor` → `motorcycle` khi thích hợp. Giữ `rider`, `people`, `van` và xe ba bánh riêng cho đến khi có quy tắc nhất quán. Đo chỉ số theo lớp và theo nguồn để thấy rõ khác biệt dashcam/drone, mất cân bằng và tỷ lệ vật thể nhỏ.

## Phạm vi và cách tái lập

- **Toàn bộ dữ liệu cục bộ:** kiểm 554.989 JPEG, gồm 123.619 JPEG trong DET BDD/VisDrone và MOT20, cộng 431.370 frame tracking bổ sung. Quét 8.254.197 dòng GT. Đọc header kích thước, SHA-256 của file và thử giải mã JPEG bằng OpenCV ở tỷ lệ 1/4; 300 ảnh/frame mẫu được giải mã ở độ phân giải gốc để vẽ overlay. Kiểm tra MAT/MP4 hoặc thành phần ngoài các bản đã tải không nằm trong phạm vi. MOT20 public proposals được kiểm cú pháp/tham chiếu, riêng khỏi GT.
- **Tọa độ và hình học:** kiểm `xyxy` nội bộ, chuyển từ `xywh` nếu nguồn quy định. MOT20 được dịch gốc pixel từ 1 thành 0 cho phép kiểm và overlay. Dùng ngưỡng IoU ≥0,95; hộp cực đoan là cạnh <1 px, tỷ lệ cạnh lớn/nhỏ >12 hoặc diện tích >90% ảnh. Các ngưỡng là tín hiệu sàng lọc. Tỷ lệ hộp lấy tổng dòng GT làm mẫu số, còn IoU báo số cặp trên 100.000 dòng GT. Phép soát tọa độ chuẩn hóa chỉ đánh dấu nếu toàn bộ tọa độ hộp dương nằm trong [0,1].
- **Trùng lặp:** SHA-256 so toàn bộ file, gồm giữa split, thành phần và dataset. DHash 64-bit của ảnh xám là chỉ mục ứng viên với Hamming ≤3. Nhóm chính kiểm tất cả bucket; nhóm mở rộng bỏ bucket >160 và lưu số bucket bỏ qua. Với frame cùng sequence, so toàn bộ cặp liền kề, không chạy mọi tổ hợp trong cùng clip. Không có cặp trùng byte giữa ba dataset. Ảnh cảnh tối có dHash gần nhưng có thể khác hẳn nội dung. Mở ảnh một số cặp và toàn bộ 13 cặp nguồn VisDrone DET/MOT được phát hiện. [Nhóm chính](statistics/leakage_core.json) · [Nhóm mở rộng](statistics/leakage_all.json)
- **Kiểm tra trực quan:** 100 ảnh/frame mỗi bộ, ưu tiên hộp bất thường, mật độ, kích thước, che khuất, nguồn cảnh và lớp hiếm, kết hợp lựa chọn theo thứ hạng hash của đường dẫn có seed cố định 125. Xem toàn bộ bảng ảnh, mở riêng các trường hợp nêu trong báo cáo và một ảnh BDD thiếu record. Số mẫu có tín hiệu hình học là BDD 7, VisDrone 12, MOT20 41. Số này gồm ca chọn chủ đích. Chỉ mục ghi ảnh gốc, annotation, lý do chọn và các cờ của từng ảnh. Kết quả sàng lọc không ước lượng tỷ lệ bỏ sót của toàn bộ dữ liệu. [BDD](samples/BDD100K/index.csv) · [VisDrone](samples/VisDrone2019/index.csv) · [MOT20](samples/MOT20/index.csv)
- **Phân loại nguồn lỗi:** các GT và JPEG được chọn có đối chiếu ZIP trong manifest. 137 record thiếu và cặp train/test trùng BDD đã được khoanh về mirror. Hộp suy biến VisDrone có trong TXT khớp ZIP. GT riêng tư và lớp phụ của MOT20 là thiết kế benchmark. Chưa đối chiếu từng ZIP MOT20 với bản phát hành, và chưa quét bản nhãn đã chuyển đổi từ bên ngoài dữ liệu nguồn. [Đối chiếu nguồn](statistics/archive_provenance.json) · [Các ca rà soát có bằng chứng](issues/review_findings.csv)

Chạy từ thư mục chứa `project/`, dùng Python có sẵn OpenCV, NumPy 2.x và Matplotlib. Các lệnh chỉ ghi bên dưới thư mục audit. Việc quét toàn bộ có thể mất vài phút tùy ổ đĩa.

~~~powershell
python -B project/reports/data_audit/scripts/scan_images.py
python -B project/reports/data_audit/scripts/audit_annotations.py
python -B project/reports/data_audit/scripts/leakage.py --scope core --max-bucket 2000
python -B project/reports/data_audit/scripts/leakage.py --scope all
python -B project/reports/data_audit/scripts/check_archives.py
python -B project/reports/data_audit/scripts/export_tables.py
python -B project/reports/data_audit/scripts/make_visuals.py
python -B project/reports/data_audit/scripts/review_similarity.py
~~~

[Script](scripts/) · [Thống kê](statistics/) · [Biểu đồ và bảng ảnh](visualizations/) · [Ảnh gốc và overlay](samples/) · [CSV theo split và kết quả rà soát](issues/)
