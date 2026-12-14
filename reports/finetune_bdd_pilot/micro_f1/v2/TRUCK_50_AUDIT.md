# Vì sao F1 xe tải chưa đạt 50%

Trên 21.927 frame của 11 clip tại IoU 0,50, ngưỡng confidence 0,60 chọn trên dev đạt 29,83% F1. Lọc hộp lặp ở góc ảnh đạt 39,09%. Kết hợp điểm theo lượt xe đạt 39,18% và làm mất 60 TP so với lọc góc riêng. Luật lọc góc xuất phát từ lỗi trên CampusFlow nên các mức có luật này là thăm dò trên benchmark đã biết.

Sau lọc góc, 709/781 FP xe tải chồng nhãn ô tô, 15 chồng nhãn xe buýt và 57 còn lại không khớp. Trong 503 FN ở ngưỡng 0,60, 263 khớp một dự đoán ô tô, 145 có hộp xe tải dưới ngưỡng, 7 có hộp phương tiện lệch và 88 thiếu hộp phương tiện đủ gần. Với 412 TP, đạt 50% F1 đòi hỏi giảm FP xuống tối đa 321. Nếu giữ 781 FP, cần ít nhất 566 TP. [FP sau lọc góc](truck_corner_residual_fp.json) · [Audit FN](truck_headroom_audit.json)

Hướng dẫn review CampusFlow xếp van chở khách vào car, còn pickup lộ thùng và panel van nhận dạng được khoang hàng vào truck. Pilot VisDrone bỏ qua mã van riêng. Lượt đối chứng MIO-TCD trước đó dùng vùng bỏ qua cho van và pickup. Các nguồn đã dùng có ít tín hiệu trực tiếp cho ranh giới van chở khách và van hàng theo quy ước CampusFlow. Sáu ảnh ví dụ minh họa kiểu lỗi và không ước lượng tỷ lệ van trong tất cả lỗi. [Quy ước review](../../../truck_visual_audit_20261208/README.md) · [Ảnh nhầm ô tô](truck_car_confusion_examples.jpg)

## Hai lượt kiểm tra cuối

- Đổi nhãn ô tô và xe tải theo phiếu của cả lượt xe trên 11 clip bổ sung 16 TP xe tải và 148 FP. F1 xe tải giảm từ 29,83% xuống 29,25%. F1 ô tô tăng từ 88,13% lên 88,28%. [Điểm đối chứng](truck_track_class_campusflow.json)
- YOLO26m fine-tune 5 epoch từ 1.750 ảnh BDD và VisDrone, có 2.717 hộp xe tải. Trên 1.448 frame dev, chọn riêng cấu hình bằng các nhóm còn lại làm F1 gộp giữ riêng giảm từ 55,19% xuống 54,41%. Lượt này thêm 2 TP và 11 FP. Checkpoint không được đưa sang CampusFlow vì lợi ích không lặp lại qua các nhóm dev. [Log fine-tune](truck_finetune/PROGRESS.md) · [Kết quả dev](truck_finetune/dev_results.json)

Đợt thử chưa đạt 50%. Mốc thăm dò 39,18% chủ yếu đến từ việc giảm báo nhầm. Trở ngại còn lại được đo trực tiếp là nhầm lớp ô tô–xe tải theo cả hai chiều, cùng thiếu bằng chứng huấn luyện đúng quy ước cho van chở khách, van chở hàng và xe bán tải. Kết luận về các kiểu xe cần được kiểm tra trên dữ liệu độc lập có quy ước tương thích.
