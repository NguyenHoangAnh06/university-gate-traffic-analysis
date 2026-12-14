# Kế hoạch thực nghiệm Detection năm lớp

Phạm vi dữ liệu Detection là **BDD100K-DET và VisDrone2019-DET**. Danh mục dùng xuyên suốt là `0 pedestrian`, `1 motorcycle`, `2 car`, `3 bus`, `4 truck`. Nền tảng chung là PyTorch/Torchvision. RetinaNet-ResNet50-FPN là mô hình tham chiếu cho thực nghiệm Ignore Region và lựa chọn dữ liệu.

| ID | Kiến trúc | Implementation | Khởi tạo dự kiến |
| --- | --- | --- | --- |
| M01 | Sliding Window + CNN | ResNet18, quét đa tỉ lệ, NMS | ImageNet |
| M02 | SSD | SSD300-VGG16 | COCO |
| M03 | RetinaNet | RetinaNet-ResNet50-FPN | COCO |
| M04 | FCOS | FCOS-ResNet50-FPN | COCO |
| M05 | Faster R-CNN | Faster R-CNN-ResNet50-FPN | COCO |

## Giai đoạn 1 — Data Preparation

P03 làm sạch theo quyết định đã duyệt và kiểm soát mức mất dữ liệu cộng dồn. P04 chuẩn hóa hai bộ riêng biệt, bảo toàn ảnh, metadata Ignore và provenance. Validation/Test giữ membership chính thức. Hồ sơ tách riêng các ca đã xử lý và hạn chế chưa xác minh đã chấp nhận. [Kế hoạch P03/P04](DATA_CLEANING_PLAN.md) · [Kết quả kiểm thử](reports/data_cleaning/DATA_VALIDATION_REPORT.md)

## Giai đoạn 2 — P05 Ignore Experiment

Sau nghiệm thu P03/P04, thực hiện đúng ba thí nghiệm trên **VisDrone2019-DET** với **RetinaNet-ResNet50-FPN pretrained COCO**.

| ID | Phương án | Xử lý trong huấn luyện |
| --- | --- | --- |
| IG01 | Original Baseline | Giữ pixel gốc, toàn bộ ảnh đã chốt và mọi GT hợp lệ của 5 lớp. Ignore chỉ nằm trong metadata. Dùng RetinaNet, target assignment và Focal Loss nguyên bản. |
| IG02 | Protected Ignore Masking | Dùng cùng ảnh và GT như IG01. Trên ảnh đầu vào train, chỉ mask phần hợp vùng Ignore ID 0 nằm ngoài hợp toàn bộ box GT hợp lệ. Giữ nguyên mọi pixel trong box GT. Dùng kiến trúc, target assignment và loss nguyên bản. |
| IG03 | Ignore Loss | Dùng cùng ảnh, pixel gốc và GT như IG01. Chạy target assignment nguyên bản trước. Trong classification loss, bỏ đúng các anchor đã được gán background có tâm nằm trong vùng Ignore ID 0. Giữ loss của mọi positive và negative ngoài vùng, cũng như trạng thái ignore sẵn có của matcher. Giữ backbone, FPN, detection head, công thức Focal Loss, chuẩn hóa loss và regression nguyên bản. |

Cả ba khóa cùng manifest train, danh sách ảnh, bounding box và mapping năm lớp. Mỗi lần chạy khởi tạo độc lập từ cùng trọng số COCO và cùng trạng thái khởi tạo của head năm lớp cho seed tương ứng. Dùng cùng random seed tương ứng, thứ tự sampling, cấu hình biến đổi ảnh, batch hiệu dụng, optimizer, lịch learning rate và số optimizer updates. Phương pháp xử lý Ignore trong huấn luyện là biến duy nhất thay đổi. ID 11 và các dòng ID 0 suy biến được bảo toàn trong metadata. Chỉ các vùng ID 0 có hình học hợp lệ được dùng cho IG02 và IG03.

Cả ba dùng ảnh và GT Validation chính thức với pixel nguyên bản, cùng evaluator và quy tắc đánh giá Ignore được khóa trước khi chạy. Báo cáo mAP@[.50:.95], AP theo lớp và chênh lệch so với IG01 trên các seed tương ứng. Kết luận dựa trên Validation và chấp nhận mọi thứ hạng, kể cả IG01 đứng đầu. Test dành cho giao thức đánh giá cuối đã khóa.

Kiểm thử IG02 bảo toàn pixel trong hợp GT, kể cả box chỉ giao một phần hoặc bị phủ toàn bộ, và chỉ thay đổi pixel thuộc phần Ignore được phép mask. Kiểm thử IG03 giữ nguyên positive trong vùng, bỏ đóng góp loss phân loại của background có tâm trong vùng và giữ background có tâm ngoài vùng. Cả hai phải khớp đường xử lý của IG01 ở ảnh không có vùng Ignore hợp lệ. [Quy tắc và tiêu chí](DATA_CLEANING_PLAN.md#4-ignore-region)

## Giai đoạn 3 — Dataset Experiment

| ID | Cấu hình RetinaNet |
| --- | --- |
| E0 | COCO pretrained, chỉ đánh giá. Chiếu nhãn gốc COCO `person/motorcycle/car/bus/truck` từ ID 1/4/3/6/8 về ID dự án 0–4. |
| E1 | Fine-tune với BDD100K-DET. |
| E2 | Fine-tune với VisDrone2019-DET và chính sách Ignore đã chọn. |
| E3 | Fine-tune với BDD100K-DET + VisDrone2019-DET theo phương án đã duyệt. |

E1–E3 khởi tạo **độc lập** từ cùng pretrained weights. Dùng Validation cố định và báo cáo riêng theo nguồn. Khóa tiêu chí chọn dữ liệu trước khi mở Test. Phép chuẩn hóa hiện tại chưa tạo tập E3.

## Giai đoạn 4 — Model Experiment

So sánh M01–M05 với chiến lược dữ liệu đã chọn. Dùng cùng tập đánh giá và danh mục lớp. Nếu IG03 được chọn, kiểm thử hành vi Ignore Loss của cả năm trước khi so sánh mô hình. Với M01, cửa sổ âm phải được xét theo GT, ignore và trạng thái annotation. Patch kế thừa split của ảnh nguồn.

## Giai đoạn 5 — Model Selection

Chọn kiến trúc theo kết quả Validation. Báo AP theo lớp, AP vật thể nhỏ, mAP, FPS/độ trễ và tài nguyên tính toán trong điều kiện đo nhất quán. Dùng Test chính thức theo kế hoạch đánh giá đã khóa.

## Giai đoạn 6 — Reimplementation

Tự xây dựng lại kiến trúc được chọn bằng PyTorch và kiểm tra tính tương đương với baseline theo giao thức cố định.

## Giai đoạn 7 — Model Improvement

| Kiến trúc | Hướng nghiên cứu theo điểm yếu đo được |
| --- | --- |
| Sliding Window + CNN | Backbone, classifier, đa tỉ lệ |
| SSD | Anchor, feature maps, NMS |
| RetinaNet | Focal Loss, FPN, anchor |
| FCOS | Center sampling, feature pyramid |
| Faster R-CNN | RPN, RoI head, FPN |

## Giai đoạn 8 — Ablation Study

Đo đóng góp của từng thay đổi bằng đối chứng, dùng cùng dữ liệu, khởi tạo và ngân sách phù hợp. Báo biến thiên theo seed khi có nhiều lần chạy.

## Giai đoạn 9 — External Test

Khóa mô hình và tham số trước khi kiểm thử cuối trên dữ liệu cổng trường tự thu thập ở Hà Nội. Dữ liệu này chỉ dùng đánh giá ngoại bộ, gồm báo cáo riêng theo bối cảnh và lớp.
