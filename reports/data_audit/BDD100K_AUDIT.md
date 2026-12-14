# BDD100K — Data Quality Audit

Ngày 24/11/2026 · [Báo cáo tổng hợp](DATA_AUDIT_SUMMARY.md)

## 1. Tóm tắt

**Chất lượng: CONDITIONAL PASS. Detection 5 lớp: CONDITIONAL PASS.** DET có đủ nhãn lớp, hình học nhất quán và ảnh đọc được. Bản mirror có 137 ảnh train thiếu bản ghi GT và một cặp ảnh train/test trùng SHA-256. Cần xử lý hai điểm này trước khi dùng dữ liệu cho so sánh mô hình. [CSV train](issues/BDD100K_DET_train.csv) · [Cặp trùng](visualizations/similarity_review_01.jpg)

## 2. Phiên bản và cấu trúc

- [`data/BDD100K/`](../../data/BDD100K/) chứa gói 100K Images train/val/test và JSON DET đời cũ từ mirror Myszz. Nhận dạng phiên bản qua tên tệp `bdd100k_labels_images_{train,val}.json` và các nhãn thực tế `person`, `motor`.
- `MOT/bdd100k/images/track/{train,val,test}` và `MOT/bdd100k/labels/box_track_20/{train,val}` là thành phần tracking 2020 bổ sung. Gói nhãn MOT có MD5 `6be40e0ca56a83ddeba2ed6bff50f9e6`, khớp checksum nhà phát hành. Gói video BDD100K đầy đủ nằm ngoài bộ đã tải. [Manifest ZIP](statistics/archive_provenance.json) · [Các thành phần và số lượng chính thức](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst)

## 3. Tính toàn vẹn

| Gói | Split | Ảnh JPEG | Bản ghi có ảnh | Dòng hộp GT |
| --- | --- | ---: | ---: | ---: |
| DET | train | 70.000 | 69.863 | 1.286.871 |
| DET | val | 10.000 | 10.000 | 185.526 |
| DET | test | 20.000 | GT giữ kín | — |
| MOT | train | 278.079 | 278.079 | 2.886.916 |
| MOT | val | 39.973 | 39.973 | 465.512 |
| MOT | test | 79.636 | GT giữ kín | — |

Tổng 497.688 ảnh. Không có JPEG rỗng, lỗi giải mã trong phép kiểm, bản ghi tham chiếu ảnh thiếu, tên ảnh trùng trong phạm vi định danh hoặc lỗi parse GT. Các hash ZIP DET khớp manifest hiện tại và số ảnh DET khớp phân chia 70K/10K/20K của bản phát hành. Hai JSON DET và 1.600 JSON MOT giải nén khớp CRC32 thành viên ZIP. Chênh 137 ảnh train DET (0,196%) đã có trong gói mirror. Chưa đối chiếu được từng record với ZIP DET do Berkeley phát hành. MOT có 3.930 frame train và 615 frame val có bản ghi GT nhưng không có hộp. [Số liệu theo split](statistics/split_summary.csv) · [Manifest ZIP](statistics/archive_provenance.json)

## 4. Annotation

Trong [JSON DET train](../../data/BDD100K/train/annotations/bdd100k_labels_images_train.json), record `0000f77c-6257be58.jpg` có thuộc tính ảnh `clear / city street / daytime`. Một hộp thực tế:

~~~json
{"id":0,"category":"traffic light","attributes":{"occluded":false,"truncated":false,"trafficLightColor":"green"},"box2d":{"x1":1125.902264,"y1":133.184488,"x2":1156.978645,"y2":210.875445}}
~~~

`name` liên kết JPEG. `id` định danh đối tượng, `category` chứa tên lớp. `box2d` là `xyxy` pixel, với cờ boolean che khuất và cắt biên. Train/val DET cục bộ có thêm `manualShape`, `manualAttributes`, `trafficLightColor` và các hình `lane`/`drivable area` ngoài hộp. Không thấy điểm confidence, visibility liên tục hay vùng ignore DET riêng trong các thuộc tính hộp quét được. [Schema của nhà phát hành](https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst) · [Thống kê trường DET](statistics/annotations_BDD100K_DET_train.json)

Ví dụ [JSON MOT train](../../data/BDD100K/MOT/bdd100k/labels/box_track_20/train/0000f77c-6257be58.json) ghi frame `0000f77c-6257be58-0000001.jpg`, track `00037555`, `category=car`, `box2d` pixel, `occluded=false`, `truncated=false`, `crowd=false`. Audit kiểm tra toàn bộ hình học, và đếm `crowd=true` ngoài nhóm hộp dương. Quy ước hai gói khác nhau, nhất là tên `person`/`pedestrian` và `motor`/`motorcycle`.

## 5. Bounding box

Trên 1.472.397 hộp DET, số cạnh 0/âm, tọa độ không hợp lệ, NaN/Inf, hộp ngoài hoàn toàn/một phần và hộp có dấu hiệu chuẩn hóa nhầm đều bằng 0. Có **1 hộp lặp tọa độ** (0,00007%), **15 cặp IoU ≥ 0,95** và **330 hộp có kích thước cần rà** (0,0224%). 15 cặp tương ứng khoảng 1,02 cặp trên 100.000 dòng hộp. Các tín hiệu có thể trùng nhau. [CSV train](issues/BDD100K_DET_train.csv) · [CSV val](issues/BDD100K_DET_val.csv)

Trong MOT, tổng train/val có 3.352.428 hộp. Phát hiện 79 hộp vượt biên một phần, 1 cạnh bằng 0, 86 lặp tọa độ và 106 cặp IoU ≥ 0,95. Hộp vượt biên ít và cần kiểm theo cờ truncation/crowd nếu tái sử dụng. [CSV MOT train](issues/BDD100K_MOT_train.csv) · [CSV MOT val](issues/BDD100K_MOT_val.csv)

## 6. Nhãn lớp

Số hộp/số ảnh chứa lớp theo DET train và val. JSON đời cũ lưu lớp bằng tên.

| Nhãn gốc | ID gốc | Ánh xạ đề xuất | Train hộp / ảnh | Val hộp / ảnh |
| --- | --- | --- | ---: | ---: |
| person | — | 0 pedestrian | 91.349 / 22.076 | 13.262 / 3.220 |
| motor | — | 1 motorcycle | 3.002 / 2.284 | 452 / 334 |
| car | — | 2 car | 713.211 / 69.072 | 102.506 / 9.879 |
| bus | — | 3 bus | 11.672 / 8.993 | 1.597 / 1.242 |
| truck | — | 4 truck | 29.971 / 18.890 | 4.245 / 2.689 |

Toàn bộ nhãn còn lại là `rider`, `bike`, `train`, `traffic sign`, `traffic light`, cùng hai loại hình ngoài hộp `lane`, `drivable area`. `rider` tách khỏi người đi bộ, và ranh giới van/pickup cần ghi thành quy tắc dự án trước khi ghép VisDrone. Không phát hiện thiếu hoặc không định nghĩa lớp ở hộp DET. Bảng CSV có cả lớp ngoài phạm vi và thống kê từng split/MOT. [Toàn bộ lớp](statistics/class_counts.csv)

## 7. Độ đầy đủ của nhãn

Xem qua bảng ảnh **100 mẫu có GT** (51 train, 49 val), sau đó phóng các ca được nêu dưới đây. Trong 100 mẫu, 7 ảnh có tín hiệu hình học tự động và mẫu 054 có thêm nghi vấn sai lớp. Số này mô tả các mẫu đã sàng lọc, không ước lượng tỷ lệ lỗi của 100K ảnh. Các nhóm mẫu gồm mật độ, kích thước, che khuất, ban ngày/đêm/chạng vạng, bus/truck/motorcycle, ca bất thường và nhóm xếp hạng ngẫu nhiên cố định. [Danh sách ảnh](samples/BDD100K/index.csv) · [Bảng ảnh đầu](visualizations/BDD100K_review_01.jpg) · [Ghi nhận rà soát](issues/review_findings.csv)

- **Thiếu cả bản ghi:** ngoài 100 mẫu, mở `54ea83be-ce461fd7.jpg`. Có xe rõ trong mưa/ngược sáng, và ảnh thuộc nhóm 137 thiếu GT. Nếu coi ảnh này là ảnh âm, các xe xuất hiện sẽ đóng góp tín hiệu nền sai. [Ảnh gốc](../../data/BDD100K/train/images/54ea83be-ce461fd7.jpg)
- **Hộp lặp:** mẫu 004 có hai ID lớp `car` trên cùng tọa độ, dễ nhìn như một hộp khi chồng ảnh. [Overlay 004](samples/BDD100K/overlay/004.jpg) · [Dòng lỗi](issues/BDD100K_DET_train.csv)
- **Sai lớp nghi vấn:** mẫu 054 có hộp `bus` quanh vật thể trông như toa đường sắt trên cầu. Cần đối chiếu clip gốc hoặc người duyệt thứ hai để chốt. Mẫu 041 cho thấy người đi bộ và `motor` được gắn lớp tách biệt. [054](samples/BDD100K/overlay/054.jpg) · [041](samples/BDD100K/overlay/041.jpg)
- Trong các ảnh có GT đã xem, xe xa hoặc bị che vẫn có hộp ở nhiều chỗ, kể cả mẫu 004 và 054. Chưa xác nhận ca gán rider thành pedestrian hoặc tỷ lệ bỏ sót riêng ngoài 137 record thiếu. Cảnh tối, phản chiếu và xe sát chân trời cần xem ở độ phân giải gốc khi rà bổ sung.

## 8. Phân bố

DET có 18,44 hộp mỗi ảnh có GT, 466 ảnh train và 80 ảnh val có bản ghi nhưng thiếu cả năm lớp mục tiêu. Ảnh DET đều 1280 × 720. Với hộp có cạnh dương và được tính, tỷ lệ nhỏ/vừa/lớn là 55,20%/32,17%/12,64% ở pixel nguồn. Tỷ lệ tính trên mọi lớp hộp. Ngưỡng diện tích là dưới 32², từ 32² đến dưới 96², và từ 96² px². Train ghi nhận 608.729/1.286.871 hộp có `occluded=true` (47,30%) và 89.188 có `truncated=true` (6,93%). Train có car gấp khoảng 238 lần motorcycle. [Histogram cạnh, diện tích và tỷ lệ khung](statistics/annotations_BDD100K_DET_train.json) · [Biểu đồ](visualizations/train_distributions.png)

## 9. Trùng ảnh và leakage

DET có một cặp trùng byte trong train, hai cặp trong val, và **một cặp train/test**. Train `abd2da13-659c6ce9.jpg` và test `f8c5cd32-6a1fb52b.jpg` cùng SHA-256 `5c9d497621227e95e4eeedb14c83fd91e1277455193d752eb5cb2b9044cef186`. Cả hai JPEG khớp CRC32 với thành viên ZIP của split tương ứng. Điều này xác nhận cặp trùng đã có trong mirror. Train/val DET có 635 cặp dHash ≤ 3 ứng viên, train/test 1.522 kể cả cặp trùng byte. Mẫu mở cho thấy nhiều va chạm hash giữa cảnh đường tối khác nhau. Các số dHash này chưa phải số cặp cùng ảnh. [CSV exact](issues/exact_duplicates_all.csv) · [Kết quả hash nhóm chính](statistics/leakage_core.json) · [Đối chiếu](visualizations/similarity_review_01.jpg)

MOT có 7/1/24 cặp trùng byte trong train/val/test tương ứng. Có 1.400/200/400 ID video trùng tên giữa DET và MOT **trong cùng split** tương ứng. Nếu gộp hai thành phần, nhóm theo video trước mọi phép chia, đồng thời giữ cặp trùng đã xác nhận ngoài phép đánh giá xuyên split. [Đối chiếu toàn bộ](statistics/leakage_all.json)

## 10. Giấy phép

Giấy phép dữ liệu Berkeley đi kèm cho phép dùng, sao chép, sửa đổi và phân phối cho nghiên cứu, giáo dục hoặc phi lợi nhuận theo các điều kiện giữ thông báo bản quyền và điều khoản. Nghiên cứu và huấn luyện học thuật thuộc mục đích được nêu. Khi công bố kết quả, ghi nguồn và dẫn giấy phép. Nếu phân phối ảnh đã xử lý hay annotation, bảo toàn các thông báo theo điều khoản. Quyền thương mại bị giới hạn theo giấy phép Berkeley. ZIP mirror mang dữ liệu gốc, chưa thấy giấy phép riêng thay thế. [Bản cục bộ](../../data/BDD100K/ORIGINAL_LICENSE.rst) · [Giấy phép dữ liệu chính thức](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst)

## 11. Vấn đề và mức độ

| Mức | Vấn đề, bằng chứng | Nguồn gốc và ảnh hưởng |
| --- | --- | --- |
| HIGH | 137/70.000 ảnh train không có record | Thành phần trong mirror, đã đối chiếu ZIP. Đối tượng thật có thể bị coi nền. |
| HIGH | Một cặp train/test trùng byte | Có trong hai ZIP mirror. Rò rỉ ít nhất một ảnh nếu dùng test làm đánh giá độc lập. |
| MEDIUM | Một hộp DET lặp, 15 cặp IoU ≥ 0,95, 330 hộp hình dạng cực đoan | Hình học nguồn giữ nguyên, cần phân biệt lỗi với hộp che khuất hoặc rộng/dẹt hợp lệ. |
| MEDIUM | Mẫu 054 nghi nhầm bus/toa tàu, chênh lệch lớp khoảng 238× | Nghi vấn ngữ nghĩa cần xác nhận. Motorcycle dễ bị áp đảo bởi car. |
| MEDIUM | MOT có một hộp cạnh 0 và 79 vượt biên một phần | Có trong nhãn MOT khớp ZIP. Ảnh hưởng nếu tái sử dụng tracking làm Detection. |

## 12. Phương án xử lý đề xuất

Sau phê duyệt, xác lập tập train theo danh sách record có GT, giải quyết trùng train/test theo quy tắc split nguồn và kiểm tra bất thường bằng CSV. Giữ `rider` ngoài lớp 0, soát lại các ca bus/truck/van và đo kết quả riêng theo nguồn, lớp và kích thước. Giữ DET là nguồn chính, đánh giá MOT bổ sung như thí nghiệm riêng nếu cần.

## 13. Kết luận chất lượng

**CONDITIONAL PASS.** Ảnh và hình học DET đọc được, nhưng khoảng trống record và ảnh trùng xác nhận ảnh hưởng tới cách chọn dữ liệu huấn luyện/đánh giá.

## 14. Kết luận Detection 5 lớp

**CONDITIONAL PASS.** Có nhãn tường minh cho cả năm lớp. Cần xử lý record thiếu, split trùng và ánh xạ tên legacy trước khi dùng cho SSD, RetinaNet, Faster R-CNN, FCOS hoặc YOLO.

## 15. Giới hạn

Độ phủ semantic dựa trên mẫu có chủ đích và một ảnh thiếu GT mở riêng. Không có ground truth DET test hay MOT test tại chỗ. Danh sách dHash là sàng lọc, và chưa xác định lỗi có xuất hiện trong gói DET Berkeley độc lập với mirror hay không. JPEG được thử giải mã ở tỷ lệ 1/4, kích thước kiểm qua header ảnh gốc.
