# Nghiên cứu: cách tạo Ground Truth detection/MOT đáng tin nhất

## Kết luận

Với 13 video giao thông tự quay, cách đáng tin nhất là **người gán nhãn quyết định, mô hình chỉ tạo đề xuất, và một người khác kiểm tra độc lập rồi xử lý bất đồng**. Không có checkpoint YOLO, tracker hay SAM nào có thể tự tạo Gold label đủ tin cậy cho cảnh nhiều xe máy, che khuất và người ngồi trên xe.

Đây là kết luận phù hợp nhất với dự án hiện tại, không phải tuyên bố rằng có một model “tốt nhất” cho mọi bộ video. Nghiên cứu về nhãn box cho thấy người gán có thể bất đồng ở ranh giới box, nhất là khi vật thể bị che khuất; sai lệch nhỏ cũng có thể làm IoU thay đổi đáng kể. Nghiên cứu đo độ đồng thuận annotation cũng cho thấy cần theo dõi bất đồng trong lúc gán, vì lựa chọn bộ nhãn dùng làm ground truth có thể làm thay đổi kết quả đánh giá. [Can We Trust Bounding Box Annotations?](https://openaccess.thecvf.com/content/CVPR2022W/VDU/papers/Murrugarra-Llerena_Can_We_Trust_Bounding_Box_Annotations_for_Object_Detection_CVPRW_2022_paper.pdf), [Nassar et al., 2019](https://arxiv.org/abs/1912.10107)

## Quy trình đề xuất cho dự án này

### 1. Khóa quy tắc nhãn trước khi gán hàng loạt

Viết một guideline ngắn, có ví dụ hình ảnh, và áp dụng giống nhau cho mọi video:

- Taxonomy dự án: `pedestrian`, `motorcycle`, `car`, `bus`, `truck`.
- Người ngồi/đứng trên xe máy không tự động thành `pedestrian`; box `person` từ YOLO phải được người kiểm tra ngữ cảnh. Xe đạp nằm ngoài taxonomy phải được đánh dấu theo chính sách đã chốt, không ép vào `motorcycle`.
- Chốt cách vẽ box khi vật thể bị che khuất/cắt mép: vẽ phần nhìn thấy hay toàn bộ phạm vi suy đoán, mức che nào vẫn gán, và khi nào gắn `uncertain/ignore`. Không để mỗi người tự quyết.
- Chốt ID: duy nhất trong từng video; giữ ID qua che khuất chỉ khi có bằng chứng liên tục đủ chắc; ID mơ hồ phải đưa vào adjudication, không để tracker quyết định.
- Khóa FPS benchmark và mapping frame ↔ timestamp nguồn. Với MOT, dùng chuỗi liên tục ở FPS đã công bố; không dùng viewer 1 FPS để chốt tính liên tục của ID.

Box annotation có tính chủ quan ở vùng khuất, và sai khác nhỏ ảnh hưởng IoU; vì vậy việc thống nhất ranh giới box quan trọng hơn việc chọn model lớn hơn. [Murrugarra-Llerena et al., CVPRW 2022](https://openaccess.thecvf.com/content/CVPR2022W/VDU/papers/Murrugarra-Llerena_Can_We_Trust_Bounding_Box_Annotations_for_Object_Detection_CVPRW_2022_paper.pdf)

### 2. Dùng model để khởi tạo, không dùng model để phê duyệt

- Dùng detector sinh candidate ở độ phân giải gốc; giữ cả candidate confidence thấp trong hàng đợi review để giảm bỏ sót.
- Candidate từ tile/ảnh crop phải là lớp phụ riêng. Không trộn tự động với box chính vì tile có thể phát hiện thêm xe nhỏ nhưng cũng có thể tạo false positive hoặc box trùng.
- Tracker chỉ đề xuất tracklet/ID. Người gán duyệt từ đầu đến cuối chuỗi, đặc biệt tại điểm xe đi vào/ra, bị che, giao cắt, tách hoặc nhập track.
- SAM 2 có thể gợi ý mask/biên hình học sau khi người gán prompt, nhưng không quyết định semantic class. Bài báo SAM 2 nêu model có thể mất hoặc nhầm đối tượng trong cảnh đông, sau che khuất dài, và chính data engine của họ vẫn có bước người khác kiểm tra masklet. Dùng SAM 2 nếu mask giúp ích; với đầu ra chỉ cần box thì không bắt buộc. [SAM 2, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/45c1f6a8cbf2da59ebf2c802b4f742cd-Paper-Conference.pdf)
- Trong thử nghiệm nội bộ vừa chạy, YOLO11m full-frame không cho thấy cải thiện ổn định so với YOLO11n; tile thêm candidate nhưng cũng thêm box đáng ngờ. Vì vậy cấu hình hiện tại nên giữ YOLO11m full-frame làm lớp đề xuất chính, tile là lớp bổ sung người kiểm tra. Đây là quyết định cho công cụ annotation, không phải kết quả benchmark hay lựa chọn model nghiên cứu.

### 3. Gán theo chuỗi liên tục và xem mọi frame Gold

- Theo plan hiện tại: pilot liên tục 25 giây ở 10 FPS tại các site đã chọn; khi pilot đạt chất lượng thì mở rộng phạm vi. Nếu công bố HOTA/IDF1 cho một đoạn, phải có annotation đầy đủ ở tất cả frame của đúng đoạn/FPS đó.
- Annotator xem video theo thời gian, xác nhận mọi đối tượng thuộc taxonomy trong từng frame, kể cả frame YOLO không có box. Chỉ sửa box YOLO có sẵn sẽ không tìm được false negative.
- Trong CVAT Track mode, keyframe và interpolation có thể giảm thao tác, nhưng phải rà lại frame trung gian; khi xe khuất/ra khỏi ảnh dùng trạng thái `outside`, và chỉ merge track sau khi xác minh là cùng xe. Tài liệu CVAT mô tả interpolation là tạo shape giữa keyframe; đây là công cụ tăng tốc, không phải kiểm chứng nhãn. [CVAT Track mode](https://docs.cvat.ai/docs/annotation/tools/track-mode-advanced/)

### 4. Reviewer kiểm tra độc lập và adjudicate bất đồng

- Người gán hoàn thành một đoạn liên tục; reviewer khác xem toàn đoạn từ đầu đến cuối và kiểm tra box, class, mọi frame trống, ID, occlusion và frame vào/ra.
- Để đo độ nhất quán, chọn thêm một mẫu phân tầng độc lập (đông/thưa, ngày/đêm, xe gần/xa, che khuất) để người thứ hai tự gán trước khi xem nhãn người thứ nhất. Sau đó đối chiếu class, missed/extra objects, IoU box và ID; mọi chênh lệch ảnh hưởng benchmark phải được adjudicate và ghi audit.
- Không lấy trung bình hai box, cũng không lấy confidence cao làm phiếu quyết định. Lưu ai sửa gì, lý do và phiên bản guideline.
- CVAT có review mode, validation/ground-truth jobs và consensus workflow để hỗ trợ phát hiện bất đồng; các tính năng đó giúp tổ chức review chứ không tự bảo đảm nhãn đúng. [CVAT Quality Control](https://docs.cvat.ai/docs/manual/basics/quality-control/), [CVAT Consensus](https://docs.cvat.ai/docs/qa-analytics/consensus/)

### 5. QA trước khi khóa Gold

1. **Đủ đối tượng:** kiểm tra cả false positive lẫn false negative bằng cách xem ảnh/video gốc, kể cả frame không có box.
2. **Box/class:** mọi box nằm trong ảnh, kích thước hợp lệ, class thuộc taxonomy; báo cáo precision/recall đối chiếu giữa hai annotator ở IoU 0.50 và 0.75, kèm phân tích riêng vật thể nhỏ/khuất thay vì chỉ báo một điểm trung bình.
3. **Track:** ID không trùng cho hai xe cùng frame; class không đổi vô lý trong track; rà các lần ID biến mất, xuất hiện lại, nhảy vị trí, cắt ngang và che khuất.
4. **Schema:** mapping frame/time, ID theo video, frame rỗng và metadata hợp lệ; không ghi đè source video.
5. **Freeze:** sau adjudication, xuất bản một phiên bản Gold có manifest, guideline version, reviewer, audit log và hash. Nếu sửa GT sau khi chấm model thì tăng phiên bản và chấm lại mọi model dưới cùng phiên bản GT.

Detection, localization và identity association là ba nhóm lỗi riêng trong MOT; HOTA được thiết kế để đo cân bằng cả ba. Dùng cách phân nhóm này để tổ chức QA thay vì xem “ID đẹp” là bằng chứng box đúng hoặc ngược lại. [HOTA, Luiten et al.](https://arxiv.org/abs/2009.07736)

## Giới hạn test set cần giữ

13 video tự quay vẫn là external test theo plan. Có thể dùng model pretrained/tracker/SAM làm công cụ tạo nhãn đề xuất và cho người gán kiểm tra, nhưng không dùng các nhãn test để train/fine-tune, chọn checkpoint, hoặc tune model nghiên cứu. Nếu cần model phù hợp xe máy Việt Nam hơn, dùng một train/validation set riêng có nguồn độc lập.

## Quyết định thực tế

**Tối ưu độ đúng:** assistant tạo proposal và kiểm tra theo chuỗi; người dùng reviewer độc lập trên toàn bộ frame Gold; các trường hợp bất đồng được adjudicate; script kiểm tra đầy đủ box/ID/time trước khi freeze. YOLO/BoT-SORT/ByteTrack/SAM 2 chỉ giảm thao tác, không thay người duyệt.
