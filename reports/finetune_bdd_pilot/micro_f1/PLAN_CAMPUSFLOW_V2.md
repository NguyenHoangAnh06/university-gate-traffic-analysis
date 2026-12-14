# Plan V2 · Tăng micro-F1 cho YOLO26x trên CampusFlow

Mục tiêu là cải thiện cấu hình YOLO26x **84,84% micro-F1 tại IoU 0,50**, với Precision 87,44%, Recall 82,40% và 2,74 FPS gồm suy luận, chấm và ghi kết quả. Giữ 13 clip gốc chỉ để test. Lượt chấm dùng 11 clip có ROI, 21.927 frame, bộ nhãn reviewed25 và năm lớp người, xe máy, ô tô, xe buýt, xe tải. Xe đạp vẫn có trong nhãn nguồn và được bỏ qua trong xử lý và chấm.

[Báo cáo Faster R-CNN COCO + M05 từ người dùng](../../../../docs/bao_cao_cai_tien_campusflow.docx) · [Kết quả YOLO đã chốt](RESULTS.md) · [Các nhánh đã thử](NEXT_EXECUTION_STATUS.md) · [Cấu hình YOLO đã khóa](campusflow_next/source_transfer/run/frozen_config.json)

Phạm vi tiếp theo tập trung vào YOLO26x và các bước xử lý đầu ra của nó. Báo cáo Word cung cấp ý tưởng về hình học, bằng chứng từ nhiều nguồn và theo thời gian. Các nguồn ứng viên trong plan này là toàn ảnh, crop hiện tại và crop bổ sung của cùng checkpoint YOLO26x.

## Ưu tiên từ báo cáo Word

| Bước trong Word | Bằng chứng trên Faster R-CNN | Chuyển sang YOLO26x |
| --- | --- | --- |
| 9 | Pha tọa độ hai nguồn tăng 1,28 điểm tại IoU 0,50 | Thử đầu tiên bằng hộp full/crop có sẵn, ghép một đối một rồi mới pha tọa độ. E2 đã thử fusion tổng quát, nên kiểm tra riêng nhóm hộp định vị sát ngưỡng. |
| 14 | Làm mượt hộp đã có tăng khoảng 0,85 điểm tại IoU 0,50 | Chỉnh tọa độ trên quỹ đạo chắc chắn. Chạy độc lập để đo phần tăng do định vị. |
| 11–13 | Lấy lại ứng viên thật, lọc hộp yếu và xét lại ứng viên bị bỏ | Ưu tiên tìm lại hộp đã detect nhưng bị lọc. Thử luật trước, sau đó mới thử bộ chấm ngữ cảnh nếu có đủ mẫu ngoài test. |
| 3–4 và 15 | Tile xa tăng recall. Tile xác nhận hộp yếu và tile nhỏ bổ sung thêm tín hiệu | YOLO đã có crop 960. Chỉ thêm tile nhỏ khi audit cho thấy còn nhiều FN mà full/crop hiện tại không có ứng viên. |
| 1–2 và 5–8, 10 | Ngưỡng theo lớp, xác nhận theo thời gian, ghép nguồn và lọc trùng | Tái dùng tín hiệu từ toàn ảnh và crop YOLO26x. E1/E2/E5 đã thử các biến thể tương tự. Kiểm tra nguy cơ xóa nhầm hai vật thể đứng sát nhau. |

Mốc Faster R-CNN **80,14% tại IoU 0,25** và **71,52% tại IoU 0,50** giúp chọn giả thuyết. Một phần cấu hình trong báo cáo được chọn trên CampusFlow. Khi cần so trực tiếp, chấm hai bộ dự đoán bằng cùng evaluator, nhãn, ROI, thứ tự ghép và frame. Chỉ dùng số tại IoU 0,50 để quyết định nâng cấp.

## Thiết kế thử nghiệm

### V2.0 · Kiểm tra cache và đo khoảng cải thiện

1. Khóa manifest clip/frame, nhãn, ROI, cấu hình và mã chấm. Chấm lại baseline để khớp từng TP/FP/FN theo lớp và clip. Xác minh cache có hộp full/crop trước NMS, score gốc, frame và tọa độ ảnh gốc. Nếu thiếu, tạo cache trên dev trước. Lấy .03/.06/.10 làm các mốc sàn thử trên dev và kiểm tra giới hạn số hộp có cắt mất ứng viên.
2. Dùng nguồn dev ngoài test đã có. R-LiViT và BDD Dark hỗ trợ phân tích phát hiện theo lớp phù hợp và sáng/tối. Dữ liệu 10 FPS VnTraffic và HELMET chỉ hỗ trợ thử hình học hoặc thời gian trên phạm vi nhãn gốc. Ghi số mẫu cho từng lớp, đặc biệt xe máy. Không gộp lớp phương tiện chung thành nhãn xe máy.
3. Trên dev, chia FN thành ba nhóm. Nhóm định vị có ứng viên cùng lớp IoU 0,25–0,49. Nhóm bị lọc có ứng viên cùng lớp IoU từ 0,50 nhưng chưa xuất. Nhóm thiếu ứng viên gồm phần còn lại. Với FP, đếm hộp trùng, nhầm lớp và nền. Báo cáo riêng người/xe máy, kích thước và ngày/đêm. Các phép truy tìm bằng nhãn chỉ dùng cho phân tích và đo trần.

### V2.1 · Chỉnh tọa độ bằng hộp cùng đối tượng

- Đối chứng gồm baseline, lấy tọa độ của nguồn còn lại, pha full/crop, làm mượt quỹ đạo và pha kết hợp làm mượt. Giữ số lượng hộp, lớp và điểm như baseline khi đo riêng tác động của tọa độ.
- Ghép full/crop cùng lớp bằng cặp ưu tiên lẫn nhau. Thử IoU tối thiểu 0,45/0,60 với trọng số nguồn bổ sung 0,25/0,50. Bỏ qua crop sát mép cắt và các cặp mơ hồ có nhiều đối tượng chồng nhau.
- Làm mượt offline khi có quan sát chắc chắn ở cả hai phía. Thử cửa sổ ±2 hoặc ±3 frame, hệ số 0,25/0,50 và chỉ sửa khi vị trí tham chiếu còn đủ khớp với hộp hiện tại. Giữ hộp gốc nếu vượt ROI hoặc có dấu hiệu đổi đối tượng. Kiểm tra riêng đoạn xe rẽ, đám đông, vật thể bị che và camera dịch chuyển.

### V2.2 · Khôi phục hộp yếu theo quỹ đạo

- Liên kết hộp baseline với chi phí IoU và khoảng cách tâm theo kích thước. Thử khoảng trống 1–3 frame với ít nhất hai quan sát mỗi phía. Tại vị trí nội suy, tìm hộp thật cùng lớp trong cache full/crop trước lọc. Khởi đầu với IoU ứng viên từ 0,35, sau đó thử mốc 0,50. Ghép một đối một và cho tối đa một hộp mỗi quỹ đạo trong mỗi frame.
- So riêng baseline, nội suy thuần, khôi phục hộp thật và khôi phục kèm xác nhận nguồn. Chỉ thử cách kéo dài khoảng trống nếu có bằng chứng trên dev rằng nối ngắn ổn định. Gắn cờ sửa hộp do mất dấu để xem lại đoạn che khuất và các cặp đối tượng gần nhau.

### V2.3 · Lọc hộp yếu và hiệu chỉnh điểm

- Thử luật kiểm tra chéo hộp nhỏ hoặc điểm thấp giữa full/crop, giới hạn ở vùng crop bao trọn hộp. Với hộp chồng nhau, thử ưu tiên hộp có quỹ đạo liên tục và xác nhận trùng qua nhiều khung. Chạy từng luật riêng trước khi ghép.
- Nếu đủ mẫu ngoài test, thử logistic và HistGradientBoosting với score theo nguồn, mức chồng, kích thước, độ sát mép, mật độ, phiếu thời gian và bằng chứng quỹ đạo. Phân biệt bài toán giữ hộp hiện có và phục hồi hộp cho đối tượng còn bỏ sót. Gắn nhãn học tại IoU 0,50, chọn ngưỡng bằng nhóm camera dev giữ riêng và chấm lại bằng ghép một đối một. Bỏ qua bộ học nếu kích thước mẫu hoặc quy ước nhãn không đủ để kiểm tra.
- Với ô tô, xe buýt và xe tải, kiểm tra ngưỡng bảo vệ trên dev và nhầm lớp theo lượt. Mốc 84,91% từng thấy khi replay ngưỡng bus/truck trên CampusFlow chỉ là bằng chứng thăm dò. Không đưa các ngưỡng đó vào cấu hình chính dựa trên kết quả test.

### V2.4 · Tile nhỏ từ YOLO26x

- Nếu V2.0 cho thấy FN thiếu ứng viên tập trung trong dải xa, thử tile 768×456, chồng khoảng 20–25%, phủ phần trên ROI và ưu tiên người/xe máy nhỏ. So baseline, tile ở mọi frame, tile ở frame chẵn và tile frame chẵn có ghép hai đầu tại frame lẻ. Đo recall tăng thêm, FP, tỷ lệ bỏ sót xe nhanh và chi phí GPU. Đo tile trên dev trước khi chạy cả 11 clip.
- Tile nhỏ đã được thử trên 1.448 ảnh dev và 467 frame video 10 FPS. Kết quả chưa cải thiện ổn định. Chỉ mở lại khi audit chỉ ra một vùng cụ thể có nhiều FN thiếu ứng viên và bị các crop hiện tại phủ kém. Kết quả D-FINE và YOLOE được lưu trong lịch sử thực nghiệm. [Kết quả V2](v2/RESULTS.md)

### V2.5 · Chấm lại hộp YOLO26x từng bị loại

1. Tái dùng cache full/crop trước gộp. Với mỗi frame, giữ dự đoán baseline làm mốc và lấy các ứng viên người, xe máy từng bị loại. Loại ứng viên trùng rõ với hộp đang giữ. Đo thêm độ bao phủ trước lọc theo lớp, kích thước và nhóm dev.
2. Tạo mẫu học trên dev. Ghép các hộp baseline trước tại IoU 0,50. Ứng viên dương phải khớp một nhãn còn bỏ sót. Khi chấm cả tập, ghép một đối một để mỗi đối tượng chỉ được tính là cứu một lần.
3. So quy tắc xác nhận chéo hiện có với logistic và HistGradientBoosting. Dùng confidence gốc, nguồn full/crop, IoU giữa hai nguồn, kích thước, khoảng cách tới mép tile và hộp lân cận. Chỉ thêm bằng chứng theo thời gian trên video liên tiếp có nhãn phù hợp với lớp được chấm. Giữ riêng nhóm camera ở vòng ngoài và chọn ngưỡng trong vòng trong. Với xe máy ít mẫu, báo cáo riêng số TP/FP và chỉ học ngưỡng nếu đủ mẫu ngoài test.
4. Chấm baseline, nhánh phục hồi, nhánh lọc đang kiểm chứng và tổ hợp. So số FN cứu được với FP tăng thêm, theo lớp, kích thước, sáng/tối và nhóm dev. Chỉ khóa ứng viên để chấm CampusFlow khi có lợi ích qua các nhóm giữ riêng. Tái dùng cache trên CPU và chỉ chạy GPU khi cần tạo đầu ra còn thiếu.

## Chốt cấu hình và báo cáo

- Chọn cấu hình bằng micro-F1 tại IoU 0,50 trên dev theo camera. IoU 0,25 dùng để phân tích recall, IoU 0,75 dùng để kiểm tra định vị. Báo cáo thêm Precision, Recall, TP/FP/FN, F1 theo lớp/kích thước/sáng tối, tốc độ và VRAM. Chạy nhánh đơn và tổ hợp thắng để đo tương tác. Dùng kết quả ghép cặp theo camera/clip để nhận diện lợi ích do một cảnh chi phối.
- Trước khi mở điểm CampusFlow, lưu cấu hình, mã và manifest đã khóa. Chạy đối chứng với baseline và một cấu hình thắng dev trên cùng 11 clip. Mốc quyết định đề xuất là tăng ít nhất **0,30 điểm phần trăm micro-F1**, khoảng bootstrap ghép cặp 95% theo clip có cận dưới trên 0 và kiểm tra riêng từng khu vực để phát hiện kết quả chi phối. Ghi rõ đánh đổi của từng lớp, đặc biệt bus/truck ít mẫu, và tốc độ theo chế độ offline. Nếu không qua, giữ 84,84%. CampusFlow đã được dùng trong các vòng trước, nên kết quả mới vẫn là so sánh trên benchmark hiện có.
- Trước mắt hoàn tất đối chiếu cấu hình V2 đã khóa trên 11 clip. V2.5 có thể chạy trên CPU song song bằng cache dev. **84,84%** là baseline tham chiếu đến khi kết quả kiểm chứng đủ điều kiện thay thế. Trước mỗi job dài, tạo và tự cập nhật `PROGRESS.md` cạnh đầu ra, có số clip/frame, giờ Việt Nam, tốc độ và đường dẫn log chi tiết. Lưu bảng ablation, cấu hình khóa, điểm theo clip/lớp và ảnh tình huống trước/sau. [Tiến độ kiểm chứng](v2/CAMPUSFLOW_PROGRESS.md)
