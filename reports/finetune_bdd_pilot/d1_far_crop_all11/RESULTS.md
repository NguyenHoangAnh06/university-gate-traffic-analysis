# D1 trên 11 video CampusFlow

Chấm 21.927 frame có ROI bằng quy tắc IoU 0,50 và confidence 0,25 trên năm lớp. A0 dùng YOLO26m COCO ở 960. D1 giữ box A0 rồi bổ sung người và xe máy từ ba ô crop chồng lấn ở dải 25–63% chiều cao. Kết quả tính theo reviewed25. Không chỉnh ngưỡng trên CampusFlow và không sửa nhãn.

| Nhóm | Precision A0 → D1 | Recall A0 → D1 | F1 A0 → D1 |
|---|---:|---:|---:|
| Toàn bộ | 91,12 → 90,46 | 47,33 → 56,67 | 62,30 → 69,68 |
| Sáng | 90,92 → 90,46 | 52,25 → 59,69 | 66,37 → 71,92 |
| Tối | 91,74 → 90,45 | 36,67 → 50,12 | 52,40 → 64,50 |

Trong video tối, recall người nhỏ tăng từ 3,38% lên 35,68% và xe máy nhỏ từ 1,92% lên 33,58%. Precision của hai lớp lần lượt giảm từ 93,73% xuống 91,10% và từ 91,15% xuống 91,00%. F1 tăng trên cả 11 video.

HUCE_001 giảm precision nhiều nhất, từ 89,20% xuống 84,83%. Sáu trong 12 ví dụ chưa ghép được với nhãn có box người lặp tại cùng một vật cạnh ô tô trắng. Một số ví dụ khác trông như người hoặc người đi xe bị nhòe. Ảnh mẫu hỗ trợ phân loại lỗi, không đủ để điều chỉnh precision đo được. [Ảnh kiểm tra](huce_001_crop_audit.jpg)

Trên 10 video sau clip đầu, lượt detect crop mất trung bình 88,4 ms/frame, gồm tiền xử lý và hậu xử lý của Ultralytics. Tính cả ghép box, chấm và ghi dự đoán là 92,6 ms/frame. Hai số đo chưa gồm đọc ảnh và lượt A0. Kết quả ở một confidence cố định. Dữ liệu D1 hiện chỉ lưu box bổ sung từ confidence 0,25, nên chưa dùng để chấm AP hoặc kiểm tra recall tại đúng precision A0 trên dev độc lập. [Metrics theo video và lớp](summary.csv) · [Thời gian](timing.json)

Giữ D1 làm ứng viên ưu tiên khi cần recall cao và dùng A0 làm đối chứng. Việc chọn cấu hình cuối cần tập dev độc lập và đo toàn pipeline.

## Đo tốc độ từ ảnh đến box đã ghép

Cùng 48 frame rải đều mỗi clip, cùng batch 4 trên RTX 4050, warm-up từng lượt và đổi thứ tự A0/D1 giữa các clip. Đo từ đọc JPEG đến serialize box trong bộ nhớ. Qua 528 frame mỗi cấu hình, A0 đạt 11,74 frame/s và D1 đạt 5,97 frame/s theo tổng thời gian. Trung vị độ trễ theo clip là 69,0 ms/frame cho A0 và 164,4 ms/frame cho D1. Phép đo không gồm ghi ra đĩa, chấm điểm hoặc tracking. [Bảng tốc độ](speed/speed.csv)

## Nhầm lớp tại confidence 0,25

Đối chiếu toàn bộ 21.927 frame với IoU 0,50. Ghép đúng lớp trước và chỉ đếm mỗi nhãn chưa ghép tối đa một lần cho các cặp nhầm. Ô tô bị gọi là truck giữ 768 lượt và ô tô bị gọi là bus giữ 165 lượt. Xe máy bị gọi là người tăng từ 2.026 lên 2.231 lượt. Người bị gọi là xe máy giảm từ 1.872 xuống 1.687 lượt. Số liệu theo box và frame. [Bảng nhầm lớp](confusion_audit/confusions.csv)

Đã soi 12 ca box nhỏ được D1 ghép với nhãn khi A0 bỏ sót, từ ba clip sáng và ba clip tối. Box xanh là reviewed25, box vàng là D1. Nhiều ví dụ cho thấy vật thể xa hoặc bị lóa. Riêng HUCE_001 frame 1617, box người chiếu lên vật thể đứng yên cạnh ô tô trắng, dù IoU với reviewed25 đạt 0,92. So cùng vị trí trên clip có 10 frame nhãn tham chiếu và 18 frame D1 bổ sung, trong đó 8 frame trùng nhau theo quy tắc không gian. Đây là vị trí cần kiểm duyệt lại trước khi coi box ghép là phát hiện đúng thực tế. [Ảnh đối chiếu](small_object_recoveries.jpg) · [Kiểm kê vị trí nghi nhiễu](huce_001_stationary_anchor_audit.json)

## AP gộp ba clip tối

Chấm trên 5.459 frame HUST_001, NEU_001 và HUCE_001. mAP50–95 của năm lớp tăng 44,47% → 47,28%. AP50–95 người tăng 39,09% → 45,59% và xe máy tăng 30,28% → 37,78%. Kết quả AP nhóm sáng và toàn bộ sẽ được tổng hợp từ lượt đang chạy. [A0](ranked/ap_preview_dark/A0.json) · [D1](ranked/ap_preview_dark/D1.json)

Ở mức precision A0 trên ba clip tối đã xem, recall người nhỏ tăng 3,38% → 27,22% (precision 93,73%), xe máy nhỏ 1,92% → 33,22% (precision 91,15%). Chọn ngưỡng trên chính nhóm test chỉ để chẩn đoán. Điều kiện triển khai cần tập dev độc lập. [Chi tiết](ranked/matched_precision_hust_001_neu_001_huce_001.json)

## AP toàn bộ và kiểm định ngoài CampusFlow

Đã chấm 21.927 frame. mAP50–95 A0 → D1: toàn bộ 48,74% → 50,27%, sáng 50,14% → 51,11%, tối 44,47% → 47,28%. Đã đối chiếu đủ 11 clip, các box tại ngưỡng 0,25 khớp lượt tính F1. [Bảng AP](ranked/ap_comparison.csv) · [Đối chiếu box](ranked/operating_point_audit.json)

Trên 512 ảnh BDD tối độc lập với CampusFlow, ở mức precision của A0, recall người nhỏ tăng 21,19% → 24,59%. Recall xe máy nhỏ giữ 8,33% với chỉ 24 box tham chiếu. Mức tăng của cả hai lớp chưa đạt 5 điểm phần trăm trên phép thử BDD này. Dữ liệu camera gắn xe khác góc CCTV và ngưỡng D1 vẫn cần kiểm tra trên dev camera cố định. [Kết quả BDD](../d1_bdd_dark_external/matched_precision.json)
