# MOT20 — Data Quality Audit

Ngày 24/11/2026 · [Báo cáo tổng hợp](DATA_AUDIT_SUMMARY.md)

## 1. Tóm tắt

**Chất lượng: PASS trong phạm vi pedestrian. Detection 5 lớp: FAIL cho sử dụng trực tiếp.** Cả tám sequence đọc được, GT train khớp số công bố và đủ 8.931 frame. Chỉ pedestrian có nhãn dương. Các lớp phụ và cảnh trùng giữa train/test cần được giữ đúng ngữ nghĩa khi xây dựng đánh giá độc lập về camera. [Thống kê train](statistics/annotations_MOT20_MOT_train.json) · [Bản phát hành MOT20](https://motchallenge.net/data/MOT20/)

## 2. Phiên bản và cấu trúc

[`data/MOT20/`](../../data/MOT20/) là layout MOTChallenge2020 gồm `train/MOT20-{01,02,03,05}` và `test/MOT20-{04,06,07,08}`. Mỗi sequence có `img1/*.jpg`, `seqinfo.ini`, `det/det.txt`. Train có `gt/gt.txt`. Gói dùng frame JPEG của video, tổng tám sequence và không có video MP4 riêng trong layout này. Nguồn byte của bản tải chưa truy ngược được từ ZIP hay manifest MOT20 tại chỗ. [Metadata mẫu](../../data/MOT20/train/MOT20-01/seqinfo.ini) · [Bản phát hành](https://motchallenge.net/data/MOT20/)

## 3. Tính toàn vẹn

| Split | Sequence | Frame | Dòng GT | Dòng proposal của detector |
| --- | --- | ---: | ---: | ---: |
| train | 01, 02, 03, 05 | 8.931 | 1.336.920 | 661.143 |
| test | 04, 06, 07, 08 | 4.479 | GT giữ kín | 361.798 |
| Tổng | 8 | 13.410 | 1.336.920 | 1.022.941 |

Mọi chỉ số frame và độ phân giải khớp `seqinfo.ini`. Số frame, GT train và số proposal theo split khớp số benchmark. Không có JPEG rỗng, lỗi giải mã, tệp annotation rỗng, lỗi parse, tham chiếu ảnh mất, thiếu frame GT trong train hoặc trùng track ID trong cùng frame. Tên frame lặp giữa sequence là quy ước và định danh bằng sequence + số frame. Test giữ kín GT theo thiết kế phát hành. [Train](statistics/annotations_MOT20_MOT_train.json) · [Test](statistics/annotations_MOT20_MOT_test.json) · [MOT20, Bảng I–III](https://arxiv.org/html/2003.09003#S3)

## 4. Annotation

Một dòng ở [MOT20-01/gt/gt.txt](../../data/MOT20/train/MOT20-01/gt/gt.txt):

~~~text
1,1,199,813,140,268,1,1,0.83643
~~~

Dạng `frame,track_id,left,top,width,height,mark,class,visibility`. Số frame và điểm gốc tọa độ ảnh bắt đầu từ 1. Box `xywh` tính theo pixel. `mark=1` là dòng hoạt động, `class=1` là pedestrian, `visibility=0.83643` là phần nhìn thấy, có thể giảm do che khuất hoặc cắt biên. Không có cờ truncation và occlusion độc lập. Mark 0 và các lớp phụ được giữ dưới dạng metadata ignore theo mục đích đánh giá pedestrian.

[MOT20-01/det/det.txt](../../data/MOT20/train/MOT20-01/det/det.txt) có dòng `1,-1,757,692,96,209,1,-1,-1,-1`. Đây là proposal detector với track ID và các cột sau score để placeholder; dữ liệu được kiểm tra cú pháp và tham chiếu frame, riêng khỏi thống kê GT. Tệp thực tế có 10 cột cho proposal và 9 cột cho GT. [Định dạng và lớp chính thức, Bảng IV–V](https://arxiv.org/html/2003.09003#S3.SS3)

## 5. Bounding box

Sau khi trừ 1 ở gốc `left,top` để kiểm theo miền pixel 0-based nội bộ, số hộp cạnh 0/âm, NaN/Inf, ngoài ảnh hoàn toàn/một phần, chuẩn hóa nghi vấn hoặc lặp tọa độ đều là **0** trên 1.336.920 hộp GT. Với dòng mẫu, cạnh dưới là `813 − 1 + 268 = 1080`, đúng sát ảnh 1080 px. Nếu đọc gốc 0 nhầm, phép kiểm lại trên số nguồn sẽ báo 44.556 hộp ngoài một phần.

Còn 5.898 hộp cực đoan theo ngưỡng sàng lọc (0,4412%) và 26 cặp IoU ≥ 0,95 (1,94 cặp/100.000 dòng GT). Do cảnh đông và có hộp vùng lớn, các tín hiệu hình dạng/chồng lấn cần đối chiếu class, visibility và track. [CSV mọi trường hợp](issues/MOT20_MOT_train.csv) · [Mẫu 001](samples/MOT20/overlay/001.jpg) · [Mẫu 004](samples/MOT20/overlay/004.jpg)

## 6. Nhãn lớp

Toàn bộ lớp có mặt trong các tệp GT train.

| ID gốc | Tên theo Bảng V | Ánh xạ đề xuất | Dòng hộp | Frame chứa lớp |
| ---: | --- | --- | ---: | ---: |
| 1 | pedestrian | 0 pedestrian | 1.134.614 | 8.931 |
| 6 | non-motorized vehicle | ngoài phạm vi/ignore của task | 12.970 | 5.556 |
| 7 | static person | giữ metadata phụ | 126.855 | 8.931 |
| 11 | occluder full | vùng/vật che | 59.992 | 8.931 |
| 13 | crowd | vùng đông | 2.489 | 2.405 |

Không có mã lớp thiếu/không định nghĩa. Các dòng lớp 1 đều có mark 1, bốn lớp phụ có mark 0. Bảng II bài báo gọi nhóm 59.992 dòng là *occluder on the ground*, trong khi tệp cục bộ đều dùng ID 11 và Bảng V định nghĩa 11 là *occluder full*. Báo cáo giữ ID thực tế, tên theo Bảng V. Bốn lớp đích motorcycle/car/bus/truck đều có **0 dòng, 0 frame có nhãn dương**. Bảng V có mã car 3 và motorbike 5, nhưng hai mã vắng mặt trong GT train cục bộ. [Bảng lớp thực tế](statistics/class_counts.csv) · [Bảng I–V](https://arxiv.org/html/2003.09003#S3)

## 7. Độ đầy đủ của nhãn

Đã sàng lọc trực quan **100 frame**, gồm 92 train qua cả bốn sequence, 8 test ở các mốc 25% và 75% của mỗi sequence. 41 mẫu train có tín hiệu kích thước/IoU tự động, một số trùng đặc tính theo video. Mẫu train bao phủ mật độ, người nhỏ/to, khu vực nhà ga, ngoài trời ban đêm, che khuất và hộp ưu tiên. Mẫu test cho biết bối cảnh, chưa thể đánh giá độ phủ GT do GT giữ kín. [Danh sách frame](samples/MOT20/index.csv) · [Ghi nhận mẫu](issues/review_findings.csv)

- Mẫu 021/055 ở nhà ga cho thấy nhiều người đi bộ tại tiền cảnh và bị che phía sau có hộp. Người đứng lâu gần quầy có ID lớp 7. Cột, bảng hiệu và vùng che có hộp lớp 11. Mẫu 055 có xe đạp hoặc vật không động cơ gắn ID 6, không ánh xạ thành motorcycle. [021](samples/MOT20/overlay/021.jpg) · [055](samples/MOT20/overlay/055.jpg)
- Mẫu 031 có nhiều người bị che một phần và hộp chồng quanh trụ. Chưa xác nhận người đi xe máy bị gán pedestrian, hay ca xe máy/ô tô/bus/truck nhìn rõ bị bỏ sót trong các frame đã mở. Không suy rộng kết quả này sang toàn bộ frame. [031](samples/MOT20/overlay/031.jpg)
- Chính sách tác giả ưu tiên pedestrian, dùng xe di chuyển và vật che như nhãn phụ nếu có. Xe đứng yên có thể nằm ngoài phạm vi chú giải nếu không che người đi bộ. Bản GT cục bộ không có bốn lớp xe đích. Nếu đưa thẳng vào loss năm lớp, xe mục tiêu xuất hiện ở bất kỳ frame nào có thể bị coi như background. Mức độ xảy ra trên bộ hiện tại chưa định lượng được. [Quy tắc của tác giả](https://arxiv.org/html/2003.09003#S2.SS1)

## 8. Phân bố

8.931 frame train đều có pedestrian. Trung bình 149,69 dòng GT/frame, gồm 127,04 pedestrian dương/frame. Trong toàn bộ GT có 599.213 dòng visibility <0,5 (44,82%), gồm cả lớp phụ. Tỷ lệ nhỏ/vừa/lớn trong các hộp dương là 0,97%/59,14%/39,89% theo 32² và 96² px². Độ phân giải train gồm 1920 × 1080 (3.211), 1173 × 880 (2.405) và 1654 × 1080 (3.315). Test có thêm 1545 × 1080 và 1920 × 734. [Histogram](statistics/annotations_MOT20_MOT_train.json) · [Biểu đồ](visualizations/train_distributions.png)

## 9. Trùng ảnh và leakage

Không có cặp JPEG trùng SHA-256 trong MOT20, xuyên split hay với BDD100K/VisDrone2019. 8.778/8.927 cặp frame train liền kề và 4.380/4.475 cặp test có dHash ≤3, phù hợp với clip liên tục. Các sequence ID khác nhau giữa train và test. Tuy vậy, ảnh train MOT20-02 và test MOT20-07 cùng góc nhìn nhà ga, thấy cùng bố trí cột, sàn, quầy và biển chỉ dẫn. MOT20-05 train và MOT20-04 test cũng có góc nhìn quảng trường rất tương đồng. Đây là bằng chứng về lặp cảnh, chưa chứng minh lặp chính xác frame hay cùng video gốc. Cần đánh giá theo nhóm camera/cảnh nếu mục tiêu là tổng quát hóa sang địa điểm mới. [Kết quả hash](statistics/leakage_core.json) · [Train nhà ga](samples/MOT20/overlay/021.jpg) · [Test nhà ga](samples/MOT20/original/071.jpg) · [Train quảng trường](samples/MOT20/overlay/001.jpg) · [Test quảng trường](samples/MOT20/original/067.jpg)

## 10. Giấy phép

Trang MOT20 chính thức ghi CC BY-NC-SA 3.0. Có thể dùng cho nghiên cứu/huấn luyện phi thương mại và công bố kết quả có ghi công. Phân phối dữ liệu hoặc annotation dẫn xuất phải ghi công và giữ cùng giấy phép. Điều kiện bên thứ ba có thể áp dụng nếu sequence được dẫn nguồn riêng, và bảng MOT20 hiện để trống cột nguồn cho tám sequence. [Giấy phép MOT20](https://motchallenge.net/data/MOT20/#license) · [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)

## 11. Vấn đề và mức độ

| Mức | Vấn đề và số lượng | Nguồn gốc, tác động |
| --- | --- | --- |
| CRITICAL cho Detection 5 lớp | 4 lớp xe thiếu nhãn dương | Giới hạn nhiệm vụ của benchmark, đủ để chặn việc ghép trực tiếp vào loss năm lớp. |
| HIGH nếu đo tổng quát hóa qua camera | Ít nhất một cặp sequence train/test cùng góc nhà ga, và một cặp cảnh quảng trường tương đồng | Quan sát ảnh cục bộ. Cần tách cảnh/camera cho phép đánh giá độc lập. |
| HIGH nếu bỏ metadata | 202.306 dòng phụ mark 0 (15,13% GT) | Thiết kế nguồn, gồm người tĩnh, vật che, vùng đông và xe không động cơ. Có thể tạo negative giả nếu bỏ qua trong pipeline. |
| MEDIUM | 5.898 hộp cực đoan, 26 cặp IoU cao | Tín hiệu sàng lọc, chưa phải lỗi ngữ nghĩa. Kiểm tra cục bộ để phân biệt đám đông và các hộp chồng thật. |
| LOW | Bảng II/Bảng V lệch tên lớp phụ so với ID 11 trong tệp | Nguồn cục bộ rõ ràng về ID. Giữ nguyên giá trị gốc trong mọi ánh xạ dẫn xuất. |

## 12. Phương án xử lý đề xuất

Dùng cho nghiên cứu hoặc đánh giá pedestrian riêng theo protocol, với mark/visibility và lớp phụ được bảo toàn. Nếu cần dùng trong bài toán năm lớp sau này, phải có tập được rà đủ cả năm lớp hoặc cơ chế loss cho partial labels đã kiểm chứng. Duy trì split công bố khi báo cáo benchmark và dùng tập camera độc lập khi đo tổng quát hóa.

## 13. Kết luận chất lượng

**PASS cho mục đích pedestrian trong phạm vi audit.** Cấu trúc đầy đủ, không có lỗi hộp suy biến và các lớp phụ phù hợp chủ đích benchmark. Cảnh chung qua split là giới hạn của đánh giá tổng quát hóa địa điểm.

## 14. Kết luận Detection 5 lớp

**FAIL cho sử dụng trực tiếp.** Bốn lớp xe không có GT dương. Ánh xạ pedestrian rồi dùng loss năm lớp chuẩn sẽ giả định độ phủ mà bản dữ liệu này không cung cấp.

## 15. Giới hạn

GT test chưa có tại chỗ. Kiểm tra trực quan ở mức sàng lọc trên 100 frame, chưa xác minh đầy đủ mọi người hoặc phương tiện. Chưa có ZIP gốc để đối chiếu byte MOT20. Proposal detector chỉ kiểm cú pháp và đối ứng frame. Phép hash chưa kiểm được mọi biến đổi hình ảnh và không thay thế kiểm nguồn camera.
