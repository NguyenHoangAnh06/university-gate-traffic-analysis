# P03 và P04 — Kế hoạch xử lý dữ liệu Detection 5 lớp

Phạm vi gồm **BDD100K-DET và VisDrone2019-DET**. Danh mục dự án giữ thứ tự `0 pedestrian`, `1 motorcycle`, `2 car`, `3 bus`, `4 truck`. Các quyết định D01–D10 đã phê duyệt xác định phạm vi triển khai. Các số liệu bên dưới mô tả ảnh nguồn và các kịch bản trước khi duyệt từng trường hợp. Nhật ký triển khai ghi riêng các quyết định và số thực tế. [Tổng hợp audit](reports/data_audit/DATA_AUDIT_SUMMARY.md) · [Báo cáo làm sạch](reports/data_cleaning/DATA_CLEANING_REPORT.md) · [Kế hoạch thực nghiệm](EXPERIMENT_PLAN.md)

## 1. Phạm vi đã chốt

1. Giữ nguyên danh sách ảnh và annotation nguồn của Validation và Test chính thức. Xử lý leakage ở phía train, dựa trên ảnh đối chiếu, hash và nguồn cảnh. Khóa danh sách trước mọi phép đánh giá mô hình.
2. Tách 137 ảnh BDD thiếu bản ghi và tiếp tục cách ly ảnh có box car suy biến của VisDrone khỏi supervised train. Hai dòng Ignore suy biến được lưu nguyên trạng và giữ ảnh chứa chúng. Chỉ hình học hợp lệ được dùng cho các phép tính vùng.
3. Giữ các hộp mục tiêu hợp lệ, ảnh train có Ignore và pixel gốc. P04 lưu riêng vùng ID 0, dòng suy biến và ID 11. Sau nghiệm thu P03/P04, so sánh IG01–IG03 bằng RetinaNet pretrained COCO trên VisDrone2019-DET và chọn theo Validation.
4. Cách ly ảnh train nghi gần trùng hoặc nghi cùng nguồn cảnh với split đánh giá. Ghi rõ đó là biện pháp phòng ngừa. Cặp train trùng hoàn toàn có GT mâu thuẫn được cách ly cả hai nếu chưa có căn cứ chọn đại diện. Giữ ứng viên gần trùng nội bộ train, box hợp lệ khác thường và nghi vấn nhãn chưa xác minh dưới dạng hạn chế.
5. Tính tác động cộng dồn trên train gốc trước khi cập nhật manifest. Dừng riêng nhóm bổ sung nếu mất quá 1% số ảnh, box mục tiêu của bất kỳ lớp nào hoặc box nhỏ (diện tích dưới 32² pixel²). Ghi số liệu cho từng nhóm và quyết định vào hồ sơ dẫn xuất.

## 2. Thiếu GT, ảnh trùng và nguồn cảnh

Bảng dưới ghi lại phân tích và kịch bản trước khi chốt đơn giản hóa. Quyết định thi hành ở mục 1 và số liệu thực tế nằm trong báo cáo P03. [Báo cáo làm sạch](reports/data_cleaning/DATA_CLEANING_REPORT.md)

| Vấn đề, nguyên nhân và tác động | Phương án và đánh đổi | Đề xuất, số lượng và kiểm tra |
| --- | --- | --- |
| **BDD train thiếu 137 GT** (0,196%). Khoảng trống đã có trong JSON của mirror, chưa xác định nguyên nhân ở bản phát hành Berkeley. Ảnh `54ea83be-ce461fd7.jpg` có xe hiện rõ. Tạo TXT rỗng cho ảnh này sẽ dạy detector coi xe là nền. | Giữ ảnh ngoài supervised train cho kết quả tái lập từ nguồn hiện có, giảm 137 ảnh. Khôi phục GT đúng phiên bản giữ được dữ liệu, cần đối chiếu danh tính/JPEG, tài liệu nguồn và đủ năm lớp. Gán nhãn thủ công có thể phục hồi ảnh nhưng tốn công và có nguy cơ khác chính sách BDD. | Gắn trạng thái `missing_gt` và đưa 137 ảnh ra khỏi train manifest có nhãn. **0 dòng GT hiện có bị mất, 69.863 ảnh có GT còn lại trước xử lý trùng.** Nghiệm thu bằng phép hiệu tên ảnh − tên record bằng đúng danh sách CSV, không có đường dẫn nào vào tập âm hoặc label rỗng. [CSV BDD train](reports/data_audit/issues/BDD100K_DET_train.csv) · [Đối chiếu ZIP](reports/data_audit/statistics/archive_provenance.json) |
| **BDD train/test cùng SHA-256.** Train `abd2da13-659c6ce9.jpg` và test `f8c5cd32-6a1fb52b.jpg` đều khớp thành viên ZIP tương ứng. Trùng ảnh làm giảm tính độc lập của test. | Giữ test và loại ảnh train khỏi danh sách sử dụng, mất một ảnh nhỏ. Bỏ ảnh test giữ được train nhưng thay đổi tập chính thức. Giữ cả hai chỉ có thể ghi chú mức độ nhiễm và không đáp ứng phép so sánh độc lập. | Giữ test, tách **1 ảnh train, 21 hộp nguồn gồm 6 car và 1 pedestrian**, thêm 26 annotation phi hộp trên cùng record không được dùng trong tập dẫn xuất. Ảnh này có GT và nằm ngoài nhóm 137. Nghiệm thu bằng SHA-256 giao giữa train dẫn xuất và mọi split đánh giá bằng 0. [Danh sách hash](reports/data_audit/issues/exact_duplicates_core.csv) · [Cặp 05](reports/data_audit/visualizations/similarity_review_01.jpg) |
| **Ảnh gần trùng xuyên split.** VisDrone cặp 16 là train `0000331_00601_d_0000844.jpg` và test-challenge `0000332_00600_d_0000028.jpg`, trùng cấu hình đường và phương tiện, khác SHA-256. BDD có 635 ứng viên dHash train/val và 1.522 train/test, trong đó có cặp trùng byte đã tính phía trên. Nhiều cặp dHash gần là cảnh thật khác nhau. | Loại theo dHash nhanh nhưng có false positive. Giữ tất cả giảm mất mẫu nhưng giữ leakage đã xác nhận. Xác nhận bằng ảnh gốc, đối sánh cấu trúc và nguồn cảnh tốn công nhưng cho phép xử lý từng cặp. | Tách **1 ảnh train VisDrone đã xác nhận, 56 dòng nguồn gồm 44 hộp mục tiêu**. Giữ test-challenge. BDD chưa có số ảnh gần trùng bổ sung đủ bằng chứng để loại. Dùng dHash làm bộ sinh ứng viên, bổ sung đối chiếu ảnh/cấu trúc và ghi trạng thái `confirmed_duplicate`, `same_source`, `different`, `unresolved`. Đối chiếu lại danh sách quyết định và kiểm toàn bộ ứng viên train–đánh giá trước khi khóa phép so sánh. [Kết quả dHash](reports/data_audit/statistics/leakage_core.json) · [Cặp 16](reports/data_audit/visualizations/similarity_review_04.jpg) · [Các cặp khác cảnh](reports/data_audit/visualizations/similarity_review_11.jpg) |
| **Nguồn cảnh xuyên split.** Trong VisDrone DET, prefix train `0000331_00601` có hai ảnh. Ảnh còn lại `0000827` cùng prefix nhưng bố cục khác cặp 16. Thêm sáu prefix giao DET/MOT từ audit, gồm 3 ảnh DET train có 280 dòng/165 hộp đích và 3 ảnh DET val có 204 dòng/150 hộp đích. Hai thành phần BDD cũng có 2.000 ID video cùng split. | Chỉ cách ly cặp gần trùng đã xác nhận giữ nhiều GT nhất, còn nhóm nguồn cần rà. Cách ly cả nhóm train nếu xác nhận cùng đoạn quay hoặc nếu chọn chính sách đánh giá độc lập theo cảnh sẽ giảm leakage, với chi phí thêm ảnh. Giữ DET độc lập với MOT tránh sai lệch đã xác nhận do ghép thành phần. | Rà riêng `0000827` với ảnh gốc và metadata nếu có. Nếu xác nhận cùng nguồn theo chuẩn đã chốt, tách thêm **1 ảnh train, 72 dòng gồm 47 hộp đích**. Gắn định danh nhóm cảnh bằng chứng, dò prefix khác và không gộp chỉ theo tên. Sáu nhóm DET/MOT gây **0 loại trừ DET** trong phạm vi này. Nghiệm thu bằng train/eval không giao nhóm nguồn đã xác nhận và manifest hai nguồn chỉ chứa DET. [Ảnh 0000827](data/VisDrone2019/VisDrone2019-DET-train/images/0000331_00601_d_0000827.jpg) · [Đối chiếu DET/MOT](reports/data_audit/issues/similarity_review_pairs.csv) · [Nhóm nguồn](reports/data_audit/statistics/leakage_all.json) |
| **Trùng ảnh nội bộ.** BDD có 1 cặp train và 2 cặp val. VisDrone có 2 cặp train và 1 cặp val. Đo bổ sung cho thấy GT khác nhau trong cả ba cặp train, kể cả một cặp VisDrone có cùng số hộp theo lớp nhưng dòng GT khác. Ảnh lặp làm tăng trọng số và có thể mang GT mâu thuẫn. | Giữ cả hai giữ nguyên baseline nhưng tính lặp ảnh. Chọn một bản dựa trên kiểm ảnh và độ phủ GT giữ được tín hiệu nhất quán. Hợp nhất nhãn thủ công có thể cứu đối tượng sót nhưng cần adjudication từng hộp. Lấy bản có nhiều hộp hơn có thể giữ cả lỗi. | Rà từng cặp train, sau xác nhận giữ một đại diện có GT đáng tin, lưu liên kết cả hai. Tối đa **1 ảnh BDD** với 22–30 hộp nguồn và 15–24 hộp đích, và **2 ảnh VisDrone** với tổng 42–55 dòng nguồn và 34–47 hộp đích, nếu chọn đại diện mà không bổ sung GT và chưa tính các đơn vị khác. Giữ membership val chính thức, ghi chú cặp trùng khi diễn giải và có thể lập đánh giá độ nhạy riêng, cố định trước thử nghiệm. Nghiệm thu bằng đối chiếu PNG/JPEG, danh sách thiếu/xung đột GT và một đại diện trên mỗi nhóm train đã duyệt. [Các nhóm SHA-256](reports/data_audit/issues/exact_duplicates_core.csv) · [Ảnh đối chiếu](reports/data_audit/visualizations/similarity_review_01.jpg) |

Sàng lọc leakage dùng ảnh, hash và provenance. Tập Test không tham gia lựa chọn chính sách hay tham số từ kết quả dự đoán. BDD test và VisDrone test-challenge thiếu GT công khai trong bản tải. VisDrone test-dev có GT được giữ dành cho lần đánh giá cuối theo kế hoạch.

Audit không tìm thấy cặp SHA-256 trùng giữa hai nguồn DET. Trong các so sánh dHash giữa hai nguồn, 162 cặp vượt điều kiện sàng lọc Hamming ≤3, gồm 80 cặp đối chiếu train của nguồn này với val/test của nguồn kia. Các cặp được mở trong audit có ví dụ khác hẳn nội dung. Cặp ứng viên VisDrone DET train/val đã mở cũng là hai cảnh khác. Chưa có loại trừ thêm từ nhóm này. Bước duyệt ưu tiên cặp có khả năng liên quan đến đánh giá, trước khi chốt manifest. [Kết quả đối chiếu hash](reports/data_audit/statistics/leakage_core.json) · [Cặp VisDrone train/val và các cặp khác nguồn](reports/data_audit/visualizations/similarity_review_11.jpg)

## 3. Hình học hộp và các vấn đề còn lại

| Vấn đề, nguyên nhân và tác động | Phương án và đánh đổi | Đề xuất, số lượng và kiểm tra |
| --- | --- | --- |
| **VisDrone có ba dòng cao bằng 0 trong train**, mỗi dòng ở một ảnh. Hai ignore ID 0 là `0000293_03401_d_0000939.txt` dòng 130 và `9999999_00590_d_0000267.txt` dòng 89. Car ID 4, score 1 là `9999985_00000_d_0000020.txt` dòng 12, `611,158,4,0,1,4,0,0`. Lỗi hình học đã có trong TXT khớp ZIP. Bbox suy biến có thể bị loader từ chối hoặc cho regression vô nghĩa. | Chỉ loại dòng car tiết kiệm ảnh nhưng có thể bỏ sót một car và tạo nền sai. Phục hồi bằng duyệt thủ công bảo toàn ảnh nếu xác định được đối tượng thật. Tạm giữ ngoài train cả ảnh car suy biến tránh tín hiệu sai trong lúc chưa đủ bằng chứng, mất 17 hộp hợp lệ. Nới chiều cao lên 1 px tạo hình học không có bằng chứng. | Hai dòng ignore được ghi log và bỏ qua khi tính vùng có diện tích, **giữ 2 ảnh và 171 hộp mục tiêu hợp lệ** ở hai ảnh. Duyệt vị trí gốc để xác minh có cần một vùng ignore thay thế. Tạm tách **1 ảnh car, 30 dòng nguồn gồm 1 car suy biến và 17 hộp đích hợp lệ**. Chỉ đưa ảnh trở lại sau khi xác nhận hộp car hoặc xác lập vùng chưa biết theo bằng chứng. Nghiệm thu bằng đối chiếu số dòng, diện tích dương và quyết định có người duyệt. [Ba dòng lỗi](reports/data_audit/issues/VisDrone2019_DET_train.csv) · [Mẫu car](reports/data_audit/samples/VisDrone2019/overlay/003.jpg) |
| **Hộp trùng tọa độ, IoU cao và hình dạng cực đoan.** BDD DET có 1 trùng tọa độ, 15 cặp IoU ≥0,95, 330 hộp cực đoan. VisDrone DET có 11, 29, 33 tương ứng. Chồng lấn có thể là hai vật thể khác nhau, hoặc người và xe, hoặc lỗi thật. | Tự xóa theo IoU/cạnh làm mất vật thể thật hoặc lớp hiếm. Giữ toàn bộ giữ được đối tượng nhưng có thể lặp supervision. Duyệt theo ảnh, class, ID và cờ nguồn cho phép sửa ca rõ ràng với chi phí người duyệt. | Rà BDD cặp car cùng tọa độ `75055858-7d04a650`, VisDrone cặp motor/people và truck/tricycle. Mặc định **0 loại tự động**. Nếu xác nhận cùng thực thể, chỉ giảm một dòng trùng và giữ hộp đại diện. Hàng chờ hình học gồm 286 ảnh train và 35 val BDD có hộp cực đoan, 27 train/3 val/2 test-dev VisDrone có hộp cực đoan, cộng các ca trùng và IoU theo CSV. Các nhóm có thể giao nhau. Nghiệm thu bằng lớp, tọa độ, ID và ảnh đối chiếu trước/sau. [CSV BDD](reports/data_audit/issues/BDD100K_DET_train.csv) · [CSV VisDrone train](reports/data_audit/issues/VisDrone2019_DET_train.csv) · [VisDrone val](reports/data_audit/issues/VisDrone2019_DET_val.csv) · [VisDrone test-dev](reports/data_audit/issues/VisDrone2019_DET_test-dev.csv) |
| **Nghi vấn sai lớp hoặc sót đối tượng ngoài ignore.** BDD val mẫu 054 nghi bus/toa tàu. VisDrone val mẫu 021 có vật thể giống xe nhỏ, chưa phân biệt motorcycle và tricycle. Audit trực quan chưa đo được tỷ lệ bỏ sót. | Sửa ngay dựa trên một người xem dễ đưa vào lỗi mới. Duyệt độc lập theo quy tắc lớp và kiểm nguồn cho biết có cần điều chỉnh. Giữ annotation chính thức giúp đối chiếu benchmark nhưng còn nhiễu đã ghi nhận. | Ghi **2 ảnh val, 1 nhãn bus nghi vấn và 1 vật thể chưa xác minh**. Giữ chính thức nguyên trạng. Nếu được duyệt, thiết kế phiên bản đánh giá phụ có patch ghi rõ và áp dụng cho cả năm, tách khỏi kết quả chuẩn. Nghiệm thu bằng ảnh gốc, quyết định và lý do cho từng ca. [Ghi nhận audit](reports/data_audit/issues/review_findings.csv) |
| **Khác dạng tọa độ và kích thước.** BDD là `xyxy`, VisDrone là `xywh` pixel. Bbox nhỏ, truncation và occlusion là phân bố nguồn. Các validator DET chưa thấy hộp vượt biên, NaN/Inf hay tọa độ chuẩn hóa lẫn lộn. | Chuẩn hóa `xyxy` pixel một lần giảm sai lệch. Làm tròn, clipping hàng loạt hoặc bỏ hộp nhỏ dễ giảm recall, đặc biệt với VisDrone. | Giữ bbox nguyên độ chính xác trong biểu diễn chuẩn và chuyển ở adapter. Kiểm tra round-trip về định dạng nguồn. Chuyển float32 ở ranh giới tensor. [Thống kê bbox](reports/data_audit/statistics/) |
| **Ảnh có GT nhưng không có lớp đích, và mất cân bằng lớp.** BDD có 466 train/80 val hợp lệ về bản ghi nhưng không có lớp đích. VisDrone có 3 train. Car/motorcycle khoảng 238× trong BDD train, car/bus khoảng 24,45× trong VisDrone train. Hai nguồn cũng khác góc camera và tỷ lệ hộp nhỏ. | Giữ ảnh nền có bản ghi và độ phủ đủ giúp học hard negatives. Loại hàng loạt có thể giảm đại diện bối cảnh. Resampling/weighting có thể cải thiện lớp hiếm nhưng đổi bài toán so sánh. | Giữ tập ảnh nguồn đã xác nhận có GT, phân biệt `verified_negative`, `ignore_only/partial` và `missing_gt`. **0 thay đổi tự động** theo số lớp đích hoặc tần suất. Báo số ảnh sau mapping, tỷ lệ theo nguồn/lớp/cỡ, và kiểm riêng cách SSD xử lý ảnh không có positive. Cân bằng nếu cần thuộc thí nghiệm train riêng, dùng cùng quy tắc cho các mô hình và chỉ chọn bằng val. [Bảng lớp](reports/data_audit/statistics/class_counts.csv) · [Phân bố train](reports/data_audit/visualizations/train_distributions.png) |

## 4. Ignore region

### Phép đo chỉ đọc

Quét toàn bộ TXT DET có GT và ghép kích thước ảnh từ manifest audit. BDD DET legacy có 0 vùng ignore tường minh trong schema đã kiểm. VisDrone **ID 0, score 0** là vùng ignore. **ID 11, score 0** là đối tượng `others` ngoài phạm vi chấm chính thức và được thống kê riêng. Test-challenge không có GT để đo.

| Split VisDrone | Ảnh có GT | Ảnh có ID 0 hợp lệ | Dòng ID 0 gốc / hợp lệ | Ảnh có ID 11 | Dòng ID 11 | Ảnh có ID 0 hoặc 11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 6.471 | 2.648 (40,92%) | 8.813 / 8.811 | 791 | 1.532 | 3.020 |
| val | 548 | 340 (62,04%) | 1.378 / 1.378 | 29 | 32 | 351 |
| test-dev | 1.610 | 533 (33,11%) | 2.180 / 2.180 | 146 | 265 | 616 |
| Tổng | 8.629 | 3.521 | 12.371 / 12.369 | 966 | 1.829 | 3.987 |

Kích thước theo hình chữ nhật ID 0 hợp lệ. P50/P95 tính trên vùng. Phần trăm phủ ảnh tính từ **hợp các vùng trong ảnh**, chỉ trên ảnh có ít nhất một vùng hợp lệ, nên không đếm hai lần phần trùng nhau.

| Split | Rộng P50/P95/max (px) | Cao P50/P95/max (px) | Diện tích P50/P95/max (px²) | Phủ hợp vùng P50/P95/max | Tổng diện tích hợp vùng (px²) |
| --- | --- | --- | --- | --- | ---: |
| train | 34 / 182 / 1.424 | 28 / 110 / 553 | 980 / 15.866 / 324.058 | 0,267% / 3,529% / 21,714% | 33.970.134 |
| val | 40 / 181 / 594 | 30 / 105 / 460 | 1.217 / 15.864,9 / 146.304 | 0,724% / 6,646% / 26,163% | 5.175.156 |
| test-dev | 29 / 130,05 / 683 | 25 / 89,05 / 312 | 712 / 9.619,3 / 113.378 | 0,277% / 3,559% / 13,609% | 5.094.722 |

Vùng ID 0 nhỏ nhất là 4/15/8 px² ở train/val/test-dev. Với ID 11, chiều rộng/cao trung vị lần lượt là 39/39, 35,5/39 và 41/37 px. Diện tích P50/P95 là 1.556/14.573,15, 1.677/10.176,7 và 1.554/14.467,4 px². Nếu dùng cả hai loại vùng trong train, diện tích hợp tăng lên **39.929.826 px²**, và P50/P95/max theo ảnh bị ảnh hưởng là **0,313%/3,567%/21,714%**.

**Chồng lấn với hộp đích.** Dùng hộp score 1, ID thuộc 1/4/6/9/10, có cạnh dương. Ba mẫu số train/val/test-dev là **272.651 / 28.795 / 60.524**. Với mỗi hộp `B`, `IoA = diện tích(B ∩ hợp vùng ID 0) / diện tích(B)`. Mỗi ô là **số hộp có giao diện tích dương / IoA ≥ 50% / IoA = 100%**. Các cột chưa trừ ảnh quarantine.

| Lớp | Train | Val | Test-dev |
| --- | ---: | ---: | ---: |
| pedestrian | 513 / 78 / 29 | 115 / 40 / 18 | 553 / 251 / 159 |
| motorcycle | 159 / 19 / 9 | 41 / 4 / 2 | 97 / 15 / 3 |
| car | 895 / 94 / 50 | 222 / 84 / 66 | 190 / 44 / 30 |
| bus | 92 / 5 / 4 | 20 / 4 / 1 | 17 / 1 / 1 |
| truck | 120 / 15 / 5 | 7 / 2 / 1 | 20 / 6 / 2 |
| Tổng | **1.779 / 211 / 97** | **405 / 134 / 88** | **877 / 317 / 195** |

Các hộp giao ID 0 nằm trên 779/116/202 ảnh. Nếu gộp thêm ID 11, tổng hộp giao/≥50%/100% là **2.478/370/130** ở train, **425/138/90** ở val, **950/329/196** ở test-dev. IoU cặp với một vùng ID 0 đạt ≥0,5 ở chỉ **1 hộp train và 0 ở val/test-dev**. IoU thấp vẫn có thể đi với việc vùng lớn phủ toàn bộ hộp nhỏ, nên dùng IoA khi đo mức phủ. Mẫu audit 074 đã thấy xe thật trong vùng ignore. [Mẫu 074](reports/data_audit/samples/VisDrone2019/overlay/074.jpg) · [Các lớp/tệp đo](reports/data_audit/statistics/class_counts.csv)

Tái lập phép đo bằng cách đọc từng dòng TXT tám trường, đổi `x,y,w,h` sang `[x,y,x+w,y+h)`, loại hình học rỗng khỏi phép tính, rồi hợp các hình chữ nhật theo từng ảnh. Có thể quét theo các dải giữa cạnh x liên tiếp và hợp khoảng y trong mỗi dải để tính diện tích nguyên. Với từng hộp dương, cắt mọi vùng vào hộp trước khi lấy hợp. Kiểm lại số dòng ID 0/11 theo từng split với CSV nguồn, đếm mỗi hộp một lần, và tách số có giao khỏi số vượt ngưỡng. Đây là phép đo hình học pixel nguồn kiểu nửa mở. Toolkit MATLAB có quy tắc raster/làm tròn riêng nên các số này không phải kết quả chạy evaluator chính thức. [Xử lý ignore trong toolkit](https://github.com/VisDrone/VisDrone2018-DET-toolkit/blob/master/utils/dropObjectsInIgr.m)

### Đánh đổi giữa ba phương án đã chốt

| Phương án | Ưu điểm | Nhược điểm và chi phí đo được |
| --- | --- | --- |
| **IG01 – Original Baseline** | Đo chất lượng Detection với pixel, GT, RetinaNet và Focal Loss nguyên bản. Ignore chỉ nằm trong metadata. | Vật thể chưa được gán nhãn trong vùng Ignore có thể tạo tín hiệu background. |
| **IG02 – Protected Ignore Masking** | Mask phần hợp vùng ID 0 nằm ngoài hợp tất cả box GT hợp lệ. Mọi pixel trong hộp GT được bảo vệ, kể cả khi hộp nằm hoàn toàn trong vùng Ignore. GT, kiến trúc và loss giữ nguyên. | Phần giao GT còn giữ cả pixel nền. Biên mask có thể làm khác phân bố ảnh và loss gốc vẫn tính tín hiệu nền từ phần đã mask. |
| **IG03 – Ignore Loss** | Giữ pixel và GT. Sau target assignment gốc, bỏ đóng góp classification loss của anchor background có tâm nằm trong hợp vùng ID 0. Giữ positive và negative ngoài vùng. | Cần truyền vùng đã biến đổi đến classification loss. Anchor có tâm ngoài vùng vẫn được tính loss khi hộp anchor giao vùng. Số anchor bị ảnh hưởng phụ thuộc ảnh đầu vào, biến đổi hình học và stride. |

Cả ba dùng cùng manifest, ảnh, GT và mapping. IG02 và IG03 chỉ dùng vùng ID 0 có hình học hợp lệ trên ảnh train đã chốt. Hai dòng ID 0 suy biến và ID 11 vẫn truy xuất được trong metadata. [Báo cáo chuẩn hóa](reports/data_cleaning/DATA_STANDARDIZATION_REPORT.md)

### Quy tắc tính loss cho IG03

- Chạy target assignment gốc của RetinaNet trên toàn bộ GT hợp lệ. So tâm anchor trong cùng hệ tọa độ với vùng ID 0 sau biến đổi hình học. Với vùng xyxy nửa mở, tâm thuộc vùng khi `xmin ≤ cx < xmax` và `ymin ≤ cy < ymax`.
- Chỉ áp mask vào classification loss của anchor đã gán background và có tâm trong vùng. Giữ nguyên mọi positive, negative ngoài vùng, trạng thái ignore sẵn có của matcher, chuẩn hóa classification loss và regression. Backbone, FPN, detection head và công thức Focal Loss giữ nguyên.
- Khóa cùng cấu hình biến đổi ảnh cho cả ba phương án. Kiểm tra vùng Ignore và GT cùng hệ tọa độ tại bước mask pixel của IG02 và bước kiểm tâm anchor của IG03. Lưu riêng hộp dương, ID 0, ID 11 và provenance trong P04.

### Khả năng hỗ trợ cần kiểm trước thực nghiệm

Ignore Experiment chỉ dùng RetinaNet. Nếu Validation chọn IG03, các dòng còn lại là điểm cần kiểm ở giai đoạn Model Experiment. Reader P04 cung cấp tensor và metadata. [Kế hoạch thực nghiệm](EXPERIMENT_PLAN.md)

| Mô hình | Hành vi chuẩn đã kiểm | Thay đổi cần thiết để hỗ trợ ignore |
| --- | --- | --- |
| SSD | Torchvision dùng GT boxes/labels, hard-negative mining trên loss phân loại. Số negative mặc định phụ thuộc số foreground. | Chặn anchor background bên trong vùng **trước mining** và ở mặt nạ tính tổng loss, giới hạn số mẫu theo background còn hợp lệ. Kiểm riêng ảnh không có positive và trường hợp không còn negative. [Torchvision SSD](https://github.com/pytorch/vision/blob/v0.24.0/torchvision/models/detection/ssd.py) |
| RetinaNet | Focal loss có sẵn cơ chế loại anchor ở trạng thái matcher `BETWEEN_THRESHOLDS`. Vùng nguồn tùy ý chưa được nạp vào matcher. | Sau gán GT, mở rộng valid-mask hoặc đặt đúng trạng thái ignore cho anchor vốn là background. Regression chỉ dùng match dương. [Torchvision RetinaNet](https://github.com/pytorch/vision/blob/v0.24.0/torchvision/models/detection/retinanet.py) |
| Faster R-CNN | RPN và RoI có sampler bỏ nhãn `-1` do match-threshold. Hai bước gán dùng hộp GT, RoI còn dùng lớp GT. | Áp dụng vùng ở **cả RPN và RoI** sau gán positive, trước lấy mẫu. Chặn objectness âm và phân loại RoI âm tương ứng, giữ GT proposal hợp lệ. [RPN](https://github.com/pytorch/vision/blob/v0.24.1/torchvision/models/detection/rpn.py) · [RoI heads](https://github.com/pytorch/vision/blob/v0.24.1/torchvision/models/detection/roi_heads.py) · [Sampler](https://github.com/pytorch/vision/blob/v0.24.1/torchvision/models/detection/_utils.py) |
| FCOS | Focal classification loss bao gồm các vị trí nền có vector lớp toàn 0. Regression/centerness dùng foreground. | Dùng focal loss chưa reduce hoặc chọn các vị trí hợp lệ trước khi reduce. Giữ mọi point dương và nhánh regression/centerness tương ứng. [Torchvision FCOS](https://github.com/pytorch/vision/blob/v0.24.0/torchvision/models/detection/fcos.py) |
| Sliding Window + ResNet18 | Lớp background nằm ở classifier cửa sổ và có ID riêng. | Khi thực nghiệm yêu cầu ignore, dùng GT/ignore lúc xét eligibility cửa sổ nghi là background. Positive và split của ảnh nguồn được bảo toàn. |

`iscrowd` trong COCO hỗ trợ ngữ nghĩa đánh giá, còn hiệu lực trong huấn luyện phụ thuộc adapter. MMDetection có đường `gt_instances_ignore`/IoF ở `MaxIoUAssigner`, mặc định tắt; đường này không bảo đảm hoạt động giống nhau cho mọi head hoặc ưu tiên positive. Nếu chuyển framework, cần xác minh lại từng cấu hình và kiểm thử chung. Nếu yêu cầu tất cả dùng loss stock, chọn lại giao thức cùng người dùng trước khi so sánh, vì các phương án stock ở bảng trên đều đánh đổi dữ liệu hoặc độ chính xác nhãn. [COCOeval](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) · [MMDetection assigner](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/models/task_modules/assigners/max_iou_assigner.py)

**Đánh giá công bằng.** Dùng một evaluator năm lớp cho mọi dự đoán. Trước hết match dự đoán với GT hợp lệ theo lớp và ngưỡng IoU. Chỉ trung hòa dự đoán chưa match nếu đạt `IoA(prediction, union(ignore)) >= 0,5` và chưa có giao đủ ngưỡng IoU với GT hợp lệ. Nhờ vậy dự đoán trùng hoặc sai lớp trên GT thật vẫn chịu phạt. Đề xuất dùng vùng ID 0 trong đánh giá chính và giữ ID 11 làm metadata, với lựa chọn đánh giá độ nhạy có ID 11 được định nghĩa trước nếu cần. Dùng cùng ngưỡng, maxDets, quy tắc xử lý tie và membership cho cả năm. Chốt giới hạn chung và kiểm cả giới hạn đầu ra mặc định của từng model, để một model không bị cắt trước ở mức thấp hơn. Báo cáo mAP@[.50:.95], AP50/AP75, AP theo lớp và nguồn, có thể thêm theo cỡ. Nếu báo giao thức chính thức VisDrone, ghi riêng vì toolkit lọc cả GT và detection trong ID 0 theo raster và chấm lớp 1–10. Điểm năm lớp của dự án dùng giao thức giữ GT dương nêu trên. [Tiền xử lý VisDrone](https://github.com/VisDrone/VisDrone2018-DET-toolkit/blob/master/utils/dropObjectsInIgr.m) · [Cách tính điểm](https://github.com/VisDrone/VisDrone2018-DET-toolkit/blob/master/utils/calcAccuracy.m)

## 5. Ánh xạ lớp, provenance và tác động dự kiến

| ID đích | BDD100K-DET legacy | VisDrone2019-DET | Quy tắc |
| --- | --- | --- | --- |
| 0 pedestrian | `person` | ID 1 `pedestrian` | Giữ riêng `rider` và ID 2 `people`. Người ngồi trên xe dùng nhãn nguồn người ngồi/lái, hộp xe hợp lệ vẫn được giữ. |
| 1 motorcycle | `motor` | ID 10 `motor` | Xe hai bánh có động cơ theo nhãn nguồn. Bicycle và xe ba bánh là ngoài phạm vi. |
| 2 car | `car` | ID 4 `car` | Giữ `van` riêng để duyệt quy tắc. |
| 3 bus | `bus` | ID 9 `bus` | Không gộp toa tàu hoặc loại xe ngoài phạm vi vào bus. |
| 4 truck | `truck` | ID 6 `truck` | Giữ nhãn nguồn cho pickup và xe hàng. Khi có xung đột giữa nguồn, duyệt theo nhóm hình thái trước khi mở rộng mapping. |

**Nguyên nhân và đánh đổi.** BDD có `rider`, VisDrone phân người theo tư thế và tách `van`, đồng thời bỏ qua một số xe đặc thù. Ánh xạ bảo thủ giảm nhiễu cross-source, đổi lại giữ một số phương tiện gần biên lớp ngoài tập dương. Gộp mọi `people` hoặc `van` tăng số hộp nhưng làm khác ngữ nghĩa, ví dụ 27.059 people và 24.956 van chỉ riêng VisDrone train. Gán lại từng ca cho phép mở rộng có kiểm soát, cần có rubric và chi phí duyệt. Đề xuất giữ nhãn nguồn, phân biệt **ngoài phạm vi đã biết** và **vùng chưa biết**. Chỉ dùng ignore bổ sung cho ca mơ hồ đã ghi quyết định, tránh chuyển toàn bộ lớp phụ thành vùng mù. [BDD schema](https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst) · [Quy tắc VisDrone](https://arxiv.org/html/2001.06303#S4.SS1)

Tác động của ánh xạ trước quarantine là **849.205 hộp đích từ 1.286.871 hộp BDD train** và **272.651 hộp có hình học dương từ 353.550 dòng VisDrone train**. Các dòng ngoài phạm vi giữ metadata nguồn. BDD có 437.666 hộp ngoài năm lớp trong train. VisDrone có 70.553 hộp score 1 của các lớp ngoài năm lớp trong train, thêm 10.345 dòng score 0. Train/val của mỗi nguồn cần kiểm lại số hộp theo lớp và nguồn, ảnh chứa lớp, hộp hợp lệ có bị mất qua adapter, và round-trip tọa độ. Adapter Torchvision khóa ánh xạ theo head và cấu hình background. [Bảng đếm audit](reports/data_audit/statistics/class_counts.csv)

| Kịch bản chỉ gồm các loại trừ định lượng ở trên | Ảnh train còn lại | Hộp đích hợp lệ còn lại |
| --- | ---: | ---: |
| BDD bỏ 137 ảnh thiếu GT và 1 ảnh đã trùng test | **69.862** | **849.198** |
| VisDrone cách ly ảnh cặp 16 và ảnh có car suy biến. Hai dòng ignore rỗng bị vô hiệu về hình học. | **6.469** | **272.590** |
| VisDrone như trên và tách thêm ảnh `0000827` nếu xác nhận theo chuẩn nhóm nguồn | **6.468** | **272.543** |

Các kịch bản chưa trừ đại diện trùng trong train hay quyết định thủ công khác. Dùng ID ảnh/annotation để tính tập hợp giao nhau trước khi chốt. Validation giữ **10.000 BDD / 548 VisDrone**. Test giữ **20.000 BDD / 1.610 VisDrone test-dev / 1.580 test-challenge**. Lưu điều khoản nguồn, tránh phân phối bản dẫn xuất khi chưa rõ giấy phép VisDrone đúng archive 2019. [Giấy phép BDD](data/BDD100K/ORIGINAL_LICENSE.rst) · [Điều khoản VisDrone trong audit](reports/data_audit/VISDRONE2019_AUDIT.md#10-giấy-phép)

## 6. Thứ tự triển khai sau phê duyệt

1. **Khóa nguồn và giao thức.** Lưu phiên bản, hash nguồn, split, schema, quy tắc ánh xạ và chính sách đánh giá. Chốt model/implementation, ngưỡng, phiên bản evaluator và quy tắc phân nhóm trước khi xem kết quả val/test.
2. **Xử lý ở cấp ảnh train.** Áp dụng các quyết định đã duyệt cho thiếu GT, trùng hoàn toàn, leakage đã xác nhận và box car suy biến. Kiểm ngưỡng 1% trước khi áp dụng cách ly bổ sung. Ghi riêng căn cứ xác nhận và nghi vấn phòng ngừa.
3. **Bảo toàn hình học và metadata.** Vô hiệu hóa hai Ignore suy biến. Giữ box hợp lệ, ghi nghi vấn nhãn và hình học vào review queue cùng quyết định cuối. Tính lại ảnh và box theo hợp các quyết định.
4. **Làm biểu diễn chuẩn và adapter.** Dùng `xyxy` pixel, ID dự án và provenance. Adapter chuyển label theo head. Sliding Window đọc hộp và trạng thái ảnh qua metadata. Giữ vùng ignore trong schema.
5. **Kiểm thử P03/P04.** So membership, hash, geometry và mapping trên toàn bộ dữ liệu. Đọc mẫu CPU để kiểm tensor. Kiểm thử assigner, loss, evaluator và trình tạo cửa sổ thuộc giai đoạn tiếp theo.

## 7. Tiêu chí nghiệm thu

Năm hàng đầu áp dụng cho P03/P04. Ba hàng cuối áp dụng cho P05 và Model Experiment.

| Nhóm | Điều kiện đạt |
| --- | --- |
| Toàn vẹn | Hash tệp gốc và danh sách ảnh của các split chính thức giữ nguyên. Mọi quyết định có source path, image ID, annotation ID nếu có, lý do, bằng chứng và trạng thái. Không có `missing_gt` vào supervised train hoặc được xuất thành negative. |
| Leakage | Không có SHA-256 trùng giữa train sử dụng và split đánh giá. Không còn cặp hoặc nhóm nguồn xuyên split đã xác nhận trong train. Mọi ứng viên đã xét có trạng thái, các ca chưa chốt được ghi riêng. Không lấy điểm Test để quyết định giữ/bỏ. |
| Hình học/lớp | Không có hộp dương suy biến hay tọa độ ngoài miền trong bản dẫn xuất trước augmentation, không có nhãn ngoài 0–4 ở biểu diễn chuẩn. Số thay đổi GT khớp log theo ID. Hộp giao ignore, hộp nhỏ và hộp chồng nhau được giữ nếu hợp lệ. |
| Metadata Ignore | Mọi dòng nguồn ID 0 truy xuất được, gồm các dòng suy biến. ID 11 lưu riêng. Hộp GT hợp lệ và pixel gốc được bảo toàn. |
| Ngưỡng mất dữ liệu | Mỗi dataset không vượt 1% số ảnh, box mục tiêu từng lớp và box nhỏ trên train gốc. Các nhóm train bị cách ly được ghi lý do. Nghi vấn tồn đọng được báo cáo như hạn chế đã chấp nhận. |
| IG02 | Mọi pixel thay đổi nằm trong hợp ID 0 hợp lệ trừ hợp toàn bộ hộp GT. Đối chiếu ảnh không có Ignore, hộp giao một phần, hộp bị phủ toàn bộ và trường hợp nhiều vùng trùng nhau. |
| IG03 | Kiểm RetinaNet với positive trong vùng, background có tâm trong và ngoài vùng, tâm nằm sát biên, anchor đã bị matcher bỏ qua và ảnh không có Ignore. Đóng góp classification loss và gradient trực tiếp bằng 0 tại background đủ điều kiện bỏ qua. Khi vùng rỗng, loss khớp IG01 trong dung sai số. |
| Công bằng | IG01–IG03 có cùng ảnh/GT train, cấu hình, seed tương ứng, ngân sách, Validation với pixel gốc và evaluator. Dùng Validation để chọn phương án. Nếu IG03 được chọn cho Model Experiment, kiểm thử thêm cơ chế ignore tương ứng của cả năm kiến trúc trước so sánh. |

## 8. Hồ sơ nghiệm thu

Quyết định áp dụng, ca giữ trong hàng chờ và số ảnh/hộp thực tế nằm trong các báo cáo P03/P04. Khóa evaluator và ngân sách chung trước khi chạy IG01–IG03. Triển khai masking, Ignore Loss và huấn luyện sau nghiệm thu P03/P04. [Làm sạch](reports/data_cleaning/DATA_CLEANING_REPORT.md) · [Chuẩn hóa](reports/data_cleaning/DATA_STANDARDIZATION_REPORT.md) · [Kiểm thử](reports/data_cleaning/DATA_VALIDATION_REPORT.md) · [Hàng chờ](reports/data_cleaning/review_queue.csv)
