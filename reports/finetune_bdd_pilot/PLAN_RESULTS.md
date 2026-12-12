# Kết luận thực nghiệm fine-tune CampusFlow

**Chọn D1 cho xử lý offline trên các góc CampusFlow đã đo khi ưu tiên giảm bỏ sót. Giữ A0 làm cấu hình nhanh và mốc đối chứng.** Chưa có cấu hình nào đạt tiêu chí recall trên camera RGB R-LiViT giữ riêng.

| Nhánh | F1 micro CampusFlow | mAP50–95 CampusFlow | Kết luận |
|---|---:|---:|---|
| A0 · YOLO26m COCO | 62,30% | 48,74% | Mốc đối chứng |
| B1 · BDD100K | 23,50% | 17,05% | Chưa đạt tiêu chí dev |
| B2 · BDD100K + VisDrone | 48,22% | 28,02% | Chưa đạt tiêu chí dev |
| B3 · BDD100K + R-LiViT RGB | 23,08% | 26,79% | Qua tiêu chí AP sáng, trượt cả hai tiêu chí recall tối |
| D1 · A0 + crop vùng xa | 69,68% | 50,27% | F1 tăng trên cả 11 clip |

Điểm trên 21.927 frame của 11 clip có ROI, dùng reviewed25 và năm lớp. F1 dùng ngưỡng khóa của từng lượt. Hai video PTIT nằm ngoài phép chấm. Xe đạp được giữ trong dữ liệu và bỏ qua khi chấm. Ở confidence chung 0,25, B3 đạt 52,31% F1 micro. [Bảng đầy đủ](CAMPUSFLOW_COMPARISON.md) · [Báo cáo B3](b3_rlivit/RESULTS.md)

D1 nâng F1 sáng 66,37% → 71,92% và F1 tối 52,40% → 64,50%. Trên RTX 4050, thông lượng đọc ảnh đến xuất box trong bộ nhớ giảm 11,74 → 5,97 FPS. Lỗi còn lại gồm nhầm xe máy thành người, nhầm ô tô thành xe tải và box nghi nhiễu trùng với nhãn tại HUCE_001. Trên camera R-LiViT giữ riêng, recall người nhỏ tối ở precision A0 giảm 17,57% → 15,76% và recall xe máy nhỏ giữ 3,13% (1/32). CampusFlow là benchmark nội bộ đã xem. Kết luận chuyển miền cần clip mới nếu muốn đánh giá triển khai ngoài các góc đã thử. [Phân tích và lỗi còn lại](d1_far_crop_all11/RESULTS.md) · [Đối chứng camera giữ riêng](b3_rlivit/dev_a0_d1/RESULTS.md)

## Đối chiếu các nhánh theo plan

- A0, B1, B2, B3 và D1 đã hoàn tất. B1/B2/B3 mỗi nhánh chạy 20 epoch. Các cấu hình train có khác biệt về batch, nên mức thay đổi không thể quy hoàn toàn cho nguồn dữ liệu.
- C1 và C2 đã chạy thăm dò từ B1. C1 cho thấy train 960 tốt hơn train 640 trên BDD nhưng thấp hơn B1 đầu vào. C2 giảm AP xe tải trên BDD và F1 xe tải trên MIO-TCD. C1/C2 chính thức và lượt lặp seed của ứng viên fine-tune có điều kiện là có checkpoint vượt tiêu chí dev. B1/B2/B3 đều trượt, nên điều kiện mở lượt đó chưa xảy ra. [C1](c1_b1_exploratory/RESULTS.md) · [C2](c2_bdd_exploratory/RESULTS.md)
- B3 thay nguồn Đà Nẵng bằng R-LiViT RGB theo yêu cầu. Dev 372 frame từ vị trí riêng, với 32 box xe máy nhỏ ban đêm theo frame. Kết luận ngoài CampusFlow giới hạn trong camera này. [Chia tập](b3_rlivit/split_lock.json)
