d# **MÔ TẢ ĐỀ TÀI**

**Tên tiếng Việt:** Nghiên cứu và phát triển hệ thống phát hiện, theo dõi đa lớp phương tiện giao thông và phân tích lưu lượng tại khu vực cổng trường đại học ở Hà Nội bằng Deep Learning.

**Tên tiếng Anh:** Deep Learning-Based Multi-Class Vehicle Detection, Tracking and Traffic Flow Analysis at University Gates in Hanoi.

## **1\. Mô tả bài toán**

Đề tài tập trung nghiên cứu và phát triển một hệ thống Deep Learning có khả năng phát hiện, phân loại và theo dõi đồng thời nhiều phương tiện giao thông trong video được ghi lại từ camera cố định, đặc biệt tại các tuyến đường xung quanh cổng trường đại học ở Hà Nội.

Các khu vực này thường xuất hiện nhiều loại phương tiện di chuyển xen kẽ với mật độ cao, đặc biệt trong giờ cao điểm. Phương tiện có thể dừng, tăng tốc, chuyển hướng, giao cắt hoặc bị che khuất bởi những phương tiện khác.

Hệ thống cần giải quyết ba nhiệm vụ chính:

**Detection and Classification:** Phát hiện và phân loại phương tiện thành năm lớp: người đi bộ(pedestrian), xe máy (motorcycle), ô tô (car), xe buýt (bus) và xe tải (truck).

**Multi-Class Multi-Object Tracking:** Gán Tracking ID riêng biệt cho từng phương tiện và người và duy trì danh tính nhất quán qua các frame, kết hợp thông tin vị trí, chuyển động, ngoại hình và lớp phương tiện.

**Traffic Flow Analysis:** Sử dụng kết quả tracking để đếm số lượng phương tiện và người theo từng lớp, xác định hướng di chuyển và thống kê lưu lượng giao thông trong khoảng thời gian xác định.

Những thách thức chính bao gồm:

- **Crowded Detection:** Phương tiện xuất hiện với mật độ cao, kích thước khác nhau và bounding box chồng lấn.
- **Occlusion:** Xe máy và các phương tiện nhỏ có thể bị che khuất bởi ô tô, xe buýt hoặc xe tải.
- **ID Switch:** Các phương tiện cùng lớp có hình dáng tương tự di chuyển sát nhau hoặc giao cắt dễ bị nhầm danh tính.
- **Inter-Class Confusion:** Một phương tiện có thể bị nhận diện sai lớp hoặc thay đổi nhãn lớp giữa các frame.
- **Complex Motion:** Phương tiện thay đổi tốc độ, hướng di chuyển, dừng hoặc quay đầu.
- **Traffic Counting Errors:** Detection sai, mất track hoặc ID Switch có thể gây đếm thiếu hay đếm trùng phương tiện.

## **2\. Mục tiêu đề tài**

Xây dựng và cải tiến hệ thống Multi-Class Vehicle Detection and Tracking, tập trung vào:

1. Nâng cao độ chính xác phát hiện và phân loại năm lớp phương tiện giao thông trong môi trường đông đúc.
2. Cải thiện khả năng theo dõi các phương tiện bị che khuất hoặc di chuyển gần nhau.
3. Giảm hiện tượng ID Switch và duy trì tính nhất quán của Tracking ID cùng nhãn lớp.
4. Phân tích lưu lượng giao thông theo lớp phương tiện, thời gian và hướng di chuyển.
5. Cân bằng giữa chất lượng Detection, Tracking và tốc độ xử lý, hướng tới khả năng hoạt động gần thời gian thực.
6. Đánh giá hiệu quả cải tiến thông qua các thí nghiệm có đối chứng trên dữ liệu công khai và dữ liệu thực tế tại Hà Nội.

## **3\. Hướng nghiên cứu dự kiến**

Hệ thống được xây dựng theo kiến trúc phân module (Modular Architecture), gồm ba thành phần chính.

### **3.1. Detection and Classification Module**

Nghiên cứu các mô hình Deep Learning để phát hiện và phân loại phương tiện trong từng frame.

Các kiến trúc ứng viên gồm SSD, RetinaNet, Faster R-CNN, FCOS và YOLO.

Các hướng cải tiến dự kiến:

- Nâng cao khả năng phát hiện phương tiện nhỏ hoặc bị che khuất một phần.
- Cải thiện khả năng phát hiện khi nhiều bounding box chồng lấn.
- Nghiên cứu cải tiến feature extraction, multi-scale feature fusion, detection head hoặc loss function.
- Fine-tune mô hình trên dữ liệu giao thông thực tế tại Hà Nội.

### **3.2. Multi-Class Tracking Module**

Nghiên cứu các phương pháp tracking-by-detection để liên kết phương tiện giữa những frame liên tiếp.

Các kiến trúc và thuật toán ứng viên gồm SORT, DeepSORT, ByteTrack, OC-SORT và BoT-SORT.

Các hướng cải tiến dự kiến:

- Kết hợp vị trí, chuyển động và đặc trưng ngoại hình khi liên kết đối tượng.
- Cải thiện khả năng duy trì ID khi phương tiện bị che khuất.
- Xây dựng cơ chế liên kết đối tượng có xét đến lớp phương tiện.
- Giảm ID Switch và hạn chế sự thay đổi nhãn lớp qua các frame.

### **3.3. Traffic Flow Analysis Module**

Xây dựng module phân tích giao thông dựa trên kết quả Detection và Tracking.

Các chức năng chính:

- Đếm số phương tiện theo từng lớp.
- Thống kê lưu lượng phương tiện theo khoảng thời gian.
- Xác định hướng di chuyển thông qua quỹ đạo tracking.
- Phân tích số lượng phương tiện đi vào hoặc đi ra khỏi vùng quan sát theo các hướng đã định nghĩa.
- Trực quan hóa kết quả bằng bảng thống kê và biểu đồ.

Module này ưu tiên sử dụng kết quả Tracking và các phương pháp xử lý quỹ đạo, không bắt buộc phải huấn luyện thêm một mô hình Deep Learning riêng.

Đề tài hướng tới việc cải tiến và huấn luyện các thành phần của Detection và Tracking, thay vì chỉ tích hợp nguyên trạng các mô hình có sẵn.

## **4\. Dữ liệu và đánh giá**

### **4.1. Dữ liệu**

Sử dụng kết hợp:

- Các bộ dữ liệu giao thông công khai phù hợp với bốn lớp phương tiện mục tiêu.
- Video thực tế được tự thu thập bằng camera cố định tại khu vực cổng các trường đại học ở Hà Nội.

Dữ liệu tự thu thập sẽ được gán nhãn với các thông tin cần thiết gồm:

- Bounding Box.
- Vehicle Class.
- Tracking ID xuyên suốt video.
- Thông tin video, camera và điều kiện ghi hình.

Dữ liệu được tổ chức thành các tập Train, Validation và Test với nguyên tắc hạn chế trùng lặp giữa các video, địa điểm và phiên ghi hình.

### **4.2. Tiêu chí đánh giá**

**Detection và Classification:**

- Precision, Recall.
- mAP@0.5, mAP@0.5:0.95.
- AP theo từng lớp phương tiện.
- Confusion Matrix.

**Multi-Class Tracking:**

- HOTA.
- IDF1.
- ID Switches (IDSW).
- MOTA.
- Kết quả tracking theo từng lớp phương tiện.

**Traffic Flow Analysis:**

- Sai số đếm phương tiện theo từng lớp.
- MAE và sai số tương đối của số lượng phương tiện.
- Độ chính xác phân loại hướng di chuyển.
- Sai số thống kê lưu lượng theo từng khoảng thời gian.

**Hiệu năng:**

- FPS và độ trễ xử lý.
- Mức sử dụng bộ nhớ GPU.
- Khả năng vận hành trên video có độ phân giải và mật độ giao thông khác nhau.

Việc đánh giá cần có baseline và các thí nghiệm ablation để xác định đóng góp riêng của những cải tiến trong Detection và Tracking.

## **5\. Kết quả dự kiến**

1. Một hệ thống Deep Learning có khả năng phát hiện, phân loại và theo dõi đồng thời bốn loại phương tiện giao thông trong video.
2. Các thành phần Detection và Tracking được nghiên cứu, cải tiến và huấn luyện phù hợp với mục tiêu đề tài.
3. Một tập dữ liệu video giao thông thực tế tại khu vực cổng trường đại học ở Hà Nội được thu thập và gán nhãn phục vụ thực nghiệm.
4. Kết quả so sánh giữa các mô hình baseline và các phương án cải tiến trên nhiều tiêu chí.
5. Một ứng dụng demo cho phép tải video lên, thực hiện Detection, Tracking, hiển thị Bounding Box, Vehicle Class và Tracking ID.
6. Chức năng đếm phương tiện theo lớp, xác định hướng di chuyển và trực quan hóa thống kê lưu lượng giao thông theo thời gian.

**Phạm vi:** Đề tài tập trung vào phân tích video từ camera cố định tại một khu vực quan sát. Không đặt mục tiêu nhận dạng biển số, nhận dạng danh tính chủ phương tiện, tracking xuyên nhiều camera hoặc xây dựng hệ thống điều khiển tín hiệu giao thông tự động.