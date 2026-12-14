# Rà nhãn xe máy R-LiViT trước train B3

Đã xem 68 frame có xe máy, gồm 36 frame tối từ vị trí 1, 3 và 7, cùng 32 frame sáng từ tám vị trí. Mẫu ưu tiên nhiều sequence và xe máy nhỏ. Box người màu xanh, box xe máy màu vàng. Đây là phép kiểm tra có chủ đích, không dùng để ước lượng tỷ lệ lỗi toàn bộ dataset.

Box người lái và xe máy tách riêng rõ ở các ca như 070/18, 116/10, 125/46 và 170/06. Một số box xe máy chứa phần chân người vì hai đối tượng chồng nhau. Cảnh tối có lóa đèn, vật thể rất nhỏ, nhòe chuyển động và một vài ca không có box người thấy rõ. Các ca khó còn nhận diện được vẫn có giá trị với CampusFlow.

Loại ba frame train 199/22, 199/30 và 199/38 vì box mục tiêu chủ yếu phủ quầng sáng, hình dạng xe máy chưa đủ rõ trên ảnh RGB cắt rộng. Loại cả frame giúp tránh tạo nhãn âm giả cho xe máy nếu chỉ xóa box. Giữ nguyên split dev theo vị trí đã khóa và ghi giới hạn của những ca lóa khi diễn giải kết quả. [Danh sách loại](exclude_train_rgb.txt)

[Ảnh 1](sheet_01.jpg) · [Ảnh 2](sheet_02.jpg) · [Ảnh 3](sheet_03.jpg) · [Ảnh 4](sheet_04.jpg) · [Ảnh 5](sheet_05.jpg) · [Ảnh 6](sheet_06.jpg) · [Manifest](samples.json)
