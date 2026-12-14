# Kiểm tra ảnh mẫu CampusFlow 1280

- HUST_001 frame 100. Cả box tham chiếu và box 1280 bao phần xe sát tường trắng, phía sau cổng nhỏ. Hai box khớp khoảng 0,83 IoU. Cảnh tối và phần bánh xe khó thấy ở ảnh toàn khung. [Ảnh xe máy](examples/D1_1280_hust_001_000100_recovered_motorcycle.jpg)
- HUST_002 frame 1. Box dư confidence 0,43 nằm trên người mặc áo sọc cạnh xe máy. Ảnh hiển thị nhãn tham chiếu và một box dư. Phân loại trùng dựa trên việc nhãn này đã được ghép với box cùng lớp khác trong phép chấm. [Ảnh box dư](examples/D1_1280_hust_002_000001_duplicate_person.jpg)

Hai ảnh cho thấy ví dụ cụ thể của từng loại lỗi. Số liệu từng clip dựa trên phép chấm đủ frame.

- HUST_001 frame 74. Box truck confidence 0,30 chứa phần xe tối ở xa, bị biển báo và cột che. Khó xác định loại xe từ riêng frame này. [Ảnh](examples/D1_1280_hust_001_000074_other_unmatched_truck.jpg)
- HUST_002 frame 713. Box truck confidence 0,33 bao xe dạng van chở khách và một phần thân cây che xe. Hình dạng và vị trí box giải thích vì sao cần kiểm tra cả lớp và độ khít. [Ảnh](examples/D1_1280_hust_002_000713_other_unmatched_truck.jpg)
