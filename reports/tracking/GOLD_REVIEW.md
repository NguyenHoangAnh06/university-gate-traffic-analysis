# Duyệt ID Gold trong CVAT

Mở job HUST_001 trước. Bốn job là các đoạn độc lập, mỗi đoạn có 250 ảnh ở 10 FPS. Dùng Track mode để mỗi đối tượng giữ cùng ID khi di chuyển và khi xuất hiện lại sau che khuất nếu xác định được. Kiểm tra box nội suy ở các frame giao cắt. Nếu chưa chắc ID, đánh dấu identity_uncertain để duyệt lại. Phạm vi là năm lớp và vùng ROI của benchmark.

Lưu annotation trước khi rời job. Chỉ xác nhận đoạn Gold sau khi người duyệt kiểm tra và thống nhất các ca chưa rõ. Khi xuất, ghép frame CVAT theo review_index trong GOLD_REVIEW_FRAMES.csv, rồi lấy video và frame để đối chiếu benchmark.

[Job CVAT](GOLD_CVAT_JOBS.json) · [Ánh xạ frame](GOLD_REVIEW_FRAMES.csv)

[Ảnh kiểm tra bản nháp HUST_001 tại bốn frame mẫu](hust_gold_saved_overlay.jpg)

Kiểm tra trực tiếp CVAT cho thấy cả bốn job đang ở bước annotation, trạng thái new. HUST_001 có 11 track nháp, NEU_002 có 6, HUCE_002 có 3 và VUTM_001 có 6. Mỗi job có 250 frame. Chỉ đưa vào bảng Gold sau khi duyệt độc lập và xác nhận phạm vi đối tượng đã được gán đầy đủ.

[Trạng thái job đã kiểm tra qua CVAT](GOLD_LIVE_STATUS.json)

## HUST_001 · người áo đỏ qua thân cây

Trong ảnh cắt theo thứ tự frame, thấy người áo đỏ đeo ba lô đen ở bên trái thân cây tại frame 24–26. Người có áo và ba lô tương tự bắt đầu lộ ở bên phải từ frame 40, rõ hơn ở frame 42–46 và tiếp tục đi sang phải. Một người áo đỏ khác mặc quần trắng vẫn hiện phía trái. Diễn biến này ủng hộ việc nối hai đoạn áo đỏ đeo ba lô, giữ cờ identity_uncertain cho lần duyệt trên video.

[Ảnh đối chiếu theo frame](hust_tree_occlusion_strip.jpg) · [Job CVAT](http://localhost:8080/tasks/27/jobs/61)
[Ảnh đối chiếu ba cặp đổi ID tại keyframe](DRAFT_ANCHOR_SWITCHES.jpg). Chỉ dùng khi soát tracker sau khi đã duyệt nhãn độc lập.
