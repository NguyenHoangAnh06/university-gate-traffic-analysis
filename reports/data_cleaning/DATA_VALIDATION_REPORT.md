# Kiểm thử P03/P04

**P03 và P04 — `COMPLETED`.** Dữ liệu đạt tiêu chí chuyển sang P05 – Ignore Experiment.

| Kiểm thử | Kết quả | Phạm vi |
|---|---|---|
| Toàn vẹn nguồn | PASS | Xác thực SHA-256 của 110.209 JPEG theo audit, kiểm kích thước và CRC32 annotation theo ZIP nguồn, khóa SHA-256 annotation. Hai lần khóa trước và sau xử lý trùng nhau. |
| Phiên bản dẫn xuất | PASS | Kiểm SHA-256 của cả 24 tệp trên bản chốt. Bước xuất đối chiếu 20 tệp được bảo vệ với bản chuẩn hóa trước, gồm toàn bộ annotation, manifest đánh giá và class mapping. Chỉ hai manifest train và hai tệp thống kê train được phép đổi. |
| Manifest và provenance | PASS | 110.209 dòng ảnh, ID chuỗi và ID số duy nhất, mọi ảnh và annotation nguồn được tham chiếu đều tồn tại. 88.492 bản ghi GT đúng ảnh, đúng split, byte offset liên tục và có thể đọc lại. |
| GT thiếu và âm tính | PASS | 137 ảnh thiếu GT ngoài supervised train và không có bản ghi annotation tạo thêm. Negative hợp lệ trả tensor box rỗng dạng `(0,4)`. Test đóng GT trả `target=None`. |
| Membership và leakage | PASS | Membership của cả năm split đánh giá khớp nguồn. Kiểm toàn bộ train cho thấy không còn nhóm SHA-256 trùng nội bộ train hoặc xuyên train–đánh giá. Hai ảnh train có leakage đã xác nhận và các ảnh train được cách ly phòng ngừa đều nằm ngoài manifest sử dụng. |
| Hình học và lớp | PASS | Tọa độ của 1.943.663 box round-trip chính xác ở định dạng lưu. Ánh xạ được xác minh cho 1.333.237 box dương, gồm GT có hình học hợp lệ được lưu cho cả các ảnh đã tách. Ba dòng VisDrone suy biến được lưu để rà soát. Không có box mục tiêu suy biến trong train sử dụng. |
| Bảo toàn Ignore | PASS | Truy xuất đủ 12.371 dòng ID 0, phân biệt hai dòng suy biến. Kiểm quy tắc ID 11 ở tất cả bản ghi. GT hợp lệ giữ tọa độ kể cả khi giao Ignore. |
| Reader và quy ước nhãn | PASS | Smoke test CPU với PyTorch 2.7.1 và Torchvision 0.22.1. Kiểm ảnh, collate, box, label, area, metadata, negative, test đóng GT và ánh xạ nhãn xuôi/ngược cho năm profile. Kiểm context của Sliding Window và split ảnh nguồn. |
| Kiểm soát mất dữ liệu | PASS | Đếm lại ảnh, box từng lớp và box nhỏ từ toàn bộ manifest và annotation. Mọi mức mất dữ liệu dưới 1%. Không có nhóm cách ly phải dừng vì vượt ngưỡng. |
| Các nghi vấn còn lại | Đã ghi nhận | Trùng gần nội bộ và nghi vấn nhãn/hình học chưa xác minh được lưu làm hạn chế. Cách ly phòng ngừa giữ phân loại `unresolved`. Nguy cơ leakage ngoài phạm vi audit vẫn tồn tại. |
| Detector forward, loss, evaluator và patch sampling | Chưa thực hiện | Kiểm thử hiện tại dừng ở dữ liệu và reader. Các thành phần này thuộc giai đoạn triển khai thực nghiệm. |

[Kết quả máy đọc được và SHA-256 bản chốt](statistics/validation.json) · [Manifest khóa cuối](../../data/processed/detection/build_manifest.json) · [Kiểm tra tái lập bản chuẩn hóa trước](statistics/reproducibility.json) · [Khóa nguồn tóm tắt](statistics/source_lock_summary.json) · [Thống kê trước/sau](statistics/split_summary.csv) · [Hàng chờ](review_queue.csv).

## Nghiệm thu

Dùng bản đã khóa cho IG01–IG03 trên VisDrone2019-DET. SHA-256 của `build_manifest.json` là `e32be0bef66e8561af6a94856fa234db33669683bda9044bbba065a040b83b0c`. Cả ba dùng cùng danh sách ảnh và GT train, ảnh Validation nguyên bản, cùng evaluator và ngân sách huấn luyện. P05 chờ triển khai riêng. [P03](DATA_CLEANING_REPORT.md) · [P04](DATA_STANDARDIZATION_REPORT.md) · [Kế hoạch thực nghiệm](../../EXPERIMENT_PLAN.md).
