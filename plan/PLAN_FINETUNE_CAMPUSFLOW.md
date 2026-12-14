# Kế hoạch fine-tune YOLO cho CampusFlow

## Mục tiêu và mốc hiện tại

Tăng recall người và xe máy nhỏ trong cảnh tối ở mức precision tương đương baseline. Giữ chất lượng ban ngày, cải thiện xe tải và đo chi phí xử lý trên RTX 4050. Đánh giá năm lớp người, xe máy, ô tô, xe buýt, xe tải. Giữ nhãn xe đạp gốc.

NEU_001 cho thấy YOLO26m ở 640, 960 và chia ô lần lượt đạt recall box nhỏ người / xe máy là 6,3% / 5,3%, 21,6% / 20,0% và 61,5% / 42,1%. Chia ô giảm precision và tốn 197,5 giây so với 71,8 giây ở 960 trên 1.809 frame. Đây là pilot trên clip đã xem, dùng để xây giả thuyết. Xe tải đạt F1 31,68% sau tinh chỉnh trên cùng tập tham chiếu.

## Dữ liệu và cách chia

- Khóa 13 video tự quay cho vai trò test. Báo cáo định lượng trên 11 video có ROI và nhãn hiện tại. Hai video PTIT chỉ tham gia khi có ROI và nhãn theo cùng giao thức. Vì NEU_001 và số liệu CampusFlow đã được dùng để chẩn đoán, gọi đây là benchmark nội bộ đã được xem. Nếu cần kết luận tổng quát hóa độc lập, thu thêm clip mới và giữ kín tới khi khóa cấu hình.
- Tạo tập phát triển gần miền đích từ camera/clip **khác 13 video**, ưu tiên CCTV Việt Nam có góc cao. Mốc khởi đầu 300–600 frame đã rà, trải nhiều camera và ngày/tối. Tách dev và train theo camera, clip hoặc phiên quay. Nếu chưa có dev gần miền đích, dùng validation ngoài dự án và ghi giới hạn. Chưa dùng CampusFlow để chọn thêm ngưỡng.
- BDD100K là nguồn khởi đầu. Lấy mẫu khoảng 4.000–8.000 ảnh train, ưu tiên ảnh đêm, đông xe, ảnh có xe máy và bus/truck. Giữ ảnh ngày và ảnh nền khó. VisDrone thêm khoảng 1.000–2.000 ảnh góc xiên, nhiều vật thể nhỏ. Đây là ngân sách ban đầu, điều chỉnh sau khi kiểm kê.
- B3 chuyển sang R-LiViT, chỉ dùng ảnh RGB và nhãn 2D đi kèm. Nguồn có camera cố định, cảnh sáng/tối, đủ năm lớp và mã vị trí/sequence. Trước khi train, soát riêng cặp người lái–xe máy và các box khó thấy trên RGB vì nguồn có thêm ảnh nhiệt. Ưu tiên giữ riêng một vị trí có cả sáng và tối cho dev nếu đủ mẫu nhỏ. Bộ CCTV Đà Nẵng lưu như phương án bổ sung.
- Soát bảng ánh xạ person/rider, pedestrian/people, motor, van và các vùng ignore. Soát 50–100 ảnh có overlay mỗi nguồn, tập trung người ngồi xe, xe tải nhỏ, box sát biên và ảnh đông. Không nhập ảnh thiếu nhãn lớp cần học theo cách khiến đối tượng đó bị coi là nền. Xuất bảng số ảnh, số box, bucket kích thước, tỷ lệ tối và nguồn của từng split. Giảm frame gần trùng trong video.

## Ma trận chạy theo thứ tự

| ID | Thay đổi chính | Đối chứng | Điều kiện chạy tiếp |
|---|---|---|---|
| A0 | YOLO26m pretrained, inference 640 và 960 trên dev | Cùng checkpoint, cùng trình chấm | Đo mốc precision, recall nhỏ, AP và thời gian |
| B1 | Fine-tune BDD100K chọn lọc ở 640 | A0, so ở từng cỡ inference | Chạy trước để kiểm tra lợi ích của thay đổi dữ liệu |
| B2 | BDD100K + VisDrone góc xiên, ở 640 | B1, cùng số bước optimizer và ngân sách ảnh | Kiểm tra recall vật thể nhỏ. Giữ tỷ lệ nguồn và ghi số ảnh đã thay |
| B3 | BDD100K + R-LiViT RGB camera cố định, ở 640 | B1, cùng ngân sách và model | Chỉ đưa ảnh đã rà quy tắc box vào train. Tách theo vị trí hoặc sequence, kiểm tra cả sáng/tối và báo độ lệch với CampusFlow |
| C1 | Nhánh dữ liệu thắng, fine-tune tiếp ở 960 hoặc train crop vùng xa | Cùng checkpoint đầu vào, chạy nhánh 640 đối chứng với cùng số bước bổ sung | Kiểm tra lợi ích của ảnh lớn/crop ngoài lợi ích inference 960 |
| C2 | Một lượt thử tăng mẫu bus/truck và ảnh dễ nhầm | Nhánh dữ liệu tốt nhất khi chưa đổi sampler | Chạy nếu truck vẫn yếu. So cặp nhầm car/van/truck/bus |
| D1 | Inference 960 toàn frame rồi chia ô ở phần đường xa | Cùng checkpoint 960, không đổi train | Chạy nếu recall box nhỏ còn thiếu và ngân sách tốc độ cho phép |

Chỉ đổi một thành phần mỗi lượt. Sau B1 có thể thử YOLOv8m với recipe thắng để biết hiệu quả phụ thuộc kiến trúc hay dữ liệu. Không cần nhân toàn bộ ma trận cho hai kiến trúc. Nếu hai nguồn cùng cải thiện và khác loại lỗi, thử một nhánh trộn cuối với phần ngân sách đã chốt.

## Recipe chạy thử

1. Dùng cùng checkpoint COCO, cùng seed và phiên bản Ultralytics. Smoke run 1 epoch, AMP, batch 2 rồi thử 4 nếu đủ VRAM. Ghi VRAM đỉnh, thời gian và kiểm tra overlay của batch. Nếu 960 thiếu VRAM, giảm batch, giữ số bước so sánh và ghi rõ. Chỉ chuyển sang YOLO26s sau khi đã đo chi phí hoặc nếu M không khả thi.
2. Lượt sàng lọc bắt đầu 20–30 epoch cho B1, B2, B3 với cùng số bước cập nhật, cùng optimizer, lịch LR và ngân sách validation. Dùng tỷ lệ cảnh tối, vật thể nhỏ và lớp hiếm đã kê trong manifest. Augmentation nhẹ theo thực tế như gamma, tương phản và nhòe. Chỉ bật augmentation bổ sung trong lượt thử riêng. Lưu checkpoint tốt nhất theo dev và chạy lại hai seed cho ứng viên cuối khi đủ thời gian.
3. Đánh giá mọi checkpoint ở 640 và 960 với cùng quy tắc box, ROI nếu có và cùng giới hạn dự đoán. Chọn confidence theo lớp trên dev. Chỉ quét NMS bổ sung sau khi xác nhận model bỏ sót do box dư hoặc xung đột. Giữ IoU ghép F1 ở 0,50 và AP50–95 qua các ngưỡng chuẩn.

## Điều kiện chọn bản cuối

- Chỉ số chính: recall người nhỏ và xe máy nhỏ trong cảnh tối tại precision của baseline 960 trên dev. Đặt mức đạt thử là tăng ít nhất 5 điểm phần trăm mỗi lớp. Báo thêm precision/recall/F1 theo lớp, AP50–95, nhầm lớp và độ trễ. Box nhỏ dùng cùng quy tắc diện tích dưới 32² px² trên frame gốc như pilot; khi so nguồn khác độ phân giải, báo thêm phân bố ở kích thước ảnh đưa vào model.
- Ngưỡng bảo vệ đề xuất: AP50–95 ban ngày giảm không quá 2 điểm phần trăm trên cùng dev. Đối với bus/truck báo cả số box và số video có lớp đó, để thấy khi kết quả phụ thuộc ít cảnh. So tốc độ sau warm-up với cùng thiết bị, batch và pipeline, tách tốc độ suy luận khỏi tổng thời gian đọc ảnh, ghép tile và lọc.
- Giữ tối đa hai ứng viên trước khi mở benchmark cuối. Khóa checkpoint, kích thước, ngưỡng và cấu hình ROI. Chấm một lượt so với A0 trên cùng 11 clip đủ nhãn. Báo kết quả theo video và theo sáng/tối. Rà mẫu bất đồng từ cả hai chiều, nhất là box mới mà model tìm thấy nhưng V268 thiếu. Ghi kết quả pilot và kết quả benchmark thành hai mục riêng.
- Đầu ra của mỗi lượt gồm manifest nguồn và split, bảng map lớp, cấu hình và log train, hash checkpoint, metrics theo video/lớp/kích thước/ánh sáng, ảnh lỗi và thời gian. Ghi vào WORK_LOG. Bản cuối nên đi kèm bảng đối chứng và danh sách lỗi còn lại để quyết định có đáng đổi model hay pipeline hay không.

## Nguồn

- [BDD100K](https://github.com/bdd100k/bdd100k)
- [VisDrone](https://github.com/VisDrone/VisDrone-Dataset)
- [Nghiên cứu CCTV Đà Nẵng](https://www.sciopen.com/article/10.32604/cmc.2026.078756?issn=1546-2218)
- [VnTraffic](https://zenodo.org/records/18195750)
- [Pilot NEU_001](../reports/yolo_reviewed25_5class/neu001_resolution_pilot/comparison.csv)
