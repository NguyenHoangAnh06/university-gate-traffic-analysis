# B3, C1 và C2

Ba nhánh này tiếp tục theo ma trận trong plan. Mốc so sánh CampusFlow hiện tại gồm A0, B1, B2 và D1. Mười ba video tự quay dành cho đánh giá, với định lượng trên 11 video có ROI. Nhãn xe đạp được giữ trong nguồn.

| Nhánh | Thiết kế đối chứng | Dữ liệu và điều kiện |
|---|---|---|
| B3 | BDD + R-LiViT RGB ở 640, so với B1 ở 640 và 960, cùng checkpoint COCO và số bước cập nhật. Ghi số ảnh BDD được thay, phân bố kích thước và sáng/tối. | Đã đọc metadata và kiểm tra bảy overlay công khai. Kiểm tra 50–100 overlay trước train, ưu tiên người lái và xe máy tối. Tách theo vị trí/sequence trước khi huấn luyện. [Ảnh đối chiếu nguồn mới](b3_rlivit_rgb_audit.jpg) |
| C1 | Hai lượt train tiếp từ cùng checkpoint của nhánh dữ liệu thắng, một lượt 640 và một lượt 960. Khớp số bước optimizer và số ảnh mỗi bước hiệu dụng. Chấm cả hai checkpoint ở inference 960. | Chờ checkpoint fine-tune qua tiêu chí dev. Nếu thử train crop, chạy thành lượt riêng với đối chứng 640 tương ứng. |
| C2 | Hai lượt train tiếp cùng checkpoint và cùng số bước. Đối chứng giữ sampler. Lượt thử tăng tỷ trọng ảnh có bus/truck và ảnh có ô tô cùng xe tải, lấy trong cùng nhóm sáng/tối. Đo thay đổi AP, F1, số box nhầm car/bus/truck và recall người/xe máy. | Chờ nhánh dữ liệu tốt nhất và xác nhận lỗi xe tải còn chiếm ưu thế. Tính số mẫu có bus/truck từ nhãn gốc trước khi đặt tỷ trọng. [Kiểm kê BDD](c2_bdd_sampler_inventory.json) |

Gate trên dev giữ nguyên theo plan. Recall vật thể nhỏ trong tối cần tăng ít nhất 5 điểm phần trăm cho cả người và xe máy ở mức precision baseline. AP50–95 ban ngày được giảm tối đa 2 điểm phần trăm. Các lượt B1 và B2 hiện có chưa đạt gate chung.

## Kiểm tra sampler C2 trên BDD

Đã tạo hai manifest ghép theo 4.096 lượt ảnh, giữ nguyên số lượt trong từng nhóm sáng/tối và giới hạn thay tối đa 10% mỗi nhóm. Lượt thử thay 204 lượt ảnh, toàn bộ thuộc nhóm tối hoặc chạng vạng. Tổng số box bus tăng 1.304 → 1.543, truck tăng 3.389 → 3.466. Số box xe máy tăng 332 → 340. Tập BDD đã lấy mẫu trước không có ảnh ban ngày đủ điều kiện thay theo quy tắc bảo toàn ảnh có xe máy, bus hoặc truck. Vì vậy cấu hình này phù hợp để thử sampler cho tối/chạng vạng và cần kiểm kê lại trên dữ liệu thắng trước khi chạy C2. Đây là kết quả đếm dữ liệu. [Manifest ghép](c2_sampler_bdd_dry_run/paired_train_manifest.csv) · [Audit](c2_sampler_bdd_dry_run/audit.json)

Runner C1 đã kiểm tra dry-run với file weights và YAML của B2 để xác nhận đường dẫn và tham số. Khi chọn được checkpoint qua tiêu chí dev, runner sẽ train cặp 640/960, ghi tiến độ từng epoch và chấm hai checkpoint ở inference 960. [Runner C1](../../scripts/run_c1_resolution_pair.py)

Cặp dữ liệu diễn tập C2 đã được tạo dưới dạng hai dataset YAML với 4.096 slot train và cùng 512 ảnh validation mỗi nhánh. Đã kiểm tra cặp tên ảnh/nhãn và đủ số lượng. Dữ liệu này kiểm tra quy trình sampler trên BDD. Tập C2 chính thức vẫn lấy từ nhánh dữ liệu đạt tiêu chí. [Kiểm kê dữ liệu đã tạo](c2_sampler_bdd_dry_run/materialized.json)

Đã xếp hàng một lượt thăm dò C2, nối tiếp cùng checkpoint B1 trên BDD với 3 epoch mỗi nhánh. Cả hai dùng chung tập validation 512 ảnh. Kết quả này đo tác động riêng của sampler trên BDD, trong khi C2 theo nhánh thắng vẫn phụ thuộc dữ liệu B3. [Log C2](c2_bdd_exploratory/C2_PROGRESS.md)

C2 thăm dò sẽ tự chấm thêm trên 133 ảnh camera cố định MIO-TCD, so A0 với hai nhánh C2. Khóa confidence 0,25 và IoU 0,50. Prediction đã ghép đúng lớp được tính trước. Prediction trùng box phương tiện chung, pickup hoặc van được bỏ qua khi không ghép được với nhãn hợp lệ. Đây là mẫu đối chứng xe trên camera Bắc Mỹ. [Mẫu MIO-TCD](mio_tcd_camera_audit.json)

Lượt C2 thăm dò cũng sẽ xuất phần kiểm tra theo cổng BDD của B1/B2: recall người nhỏ và xe máy nhỏ trong tối tại precision A0, AP50–95 ban ngày và danh sách tiêu chí chưa đạt. Đánh giá camera cố định MIO-TCD tiếp tục theo giao thức riêng.

C2 thăm dò đã hoàn tất 6/6 epoch. Tăng mẫu không cải thiện AP xe tải trên BDD và giảm F1 xe tải trên MIO-TCD. Kết quả đã chốt cho cấu hình đã thử. C1 và C2 theo nguồn thắng vẫn chờ dữ liệu/checkpoint đủ điều kiện. [Kết quả C2](c2_bdd_exploratory/RESULTS.md)

C1 thăm dò đã chạy từ B1 trên BDD, 3 epoch ở mỗi cỡ 640 và 960, cùng batch 2. Cả hai sẽ được chấm ở inference 960. Kết quả đo tác động độ phân giải train trên nhánh B1 và không thay cho kiểm tra checkpoint đạt tiêu chí dev. [Tiến độ C1](c1_b1_exploratory/C1_PROGRESS.md)

C1 thăm dò đã hoàn tất và chấm đủ hai checkpoint. Train 960 đạt 33,64% mAP50–95 trên BDD so với 31,50% khi train 640 và 34,02% của checkpoint B1 đầu vào. Cả hai không qua cổng BDD sáng/tối. [Kết quả C1](c1_b1_exploratory/RESULTS.md)
