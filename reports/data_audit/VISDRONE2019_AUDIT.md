# VisDrone2019 — Data Quality Audit

Ngày 24/11/2026 · [Báo cáo tổng hợp](DATA_AUDIT_SUMMARY.md)

## 1. Tóm tắt

**Chất lượng: CONDITIONAL PASS. Detection 5 lớp: CONDITIONAL PASS.** DET có đủ năm lớp. Ba hộp train có chiều cao 0, trong đó một hộp là car được tính và hai hộp là vùng ignore. Cần bảo toàn ignore trong pipeline. Kiểm tra ảnh xác nhận một cặp gần trùng giữa DET train/test-challenge và sáu nguồn cảnh nằm ở split khác nhau khi xét đồng thời DET/MOT. [CSV bbox](issues/VisDrone2019_DET_train.csv) · [Cặp DET train/test-challenge](visualizations/similarity_review_04.jpg) · [Đối chiếu DET/MOT](issues/similarity_review_pairs.csv)

## 2. Phiên bản và cấu trúc

[`data/VisDrone2019/`](../../data/VisDrone2019/) gồm bốn gói `VisDrone2019-DET-{train,val,test-dev,test-challenge}` từ mirror Ultralytics. Từng gói DET có `images/*.jpg` và các split có GT có `annotations/*.txt`. Junction `MOT/` gồm ba gói VisDrone2019-MOT từ mirror vanthanh, chứa `sequences/<sequence>/*.jpg` và `annotations/<sequence>.txt`. Các bộ ảnh/video cho nhiệm vụ VID/SOT riêng không thuộc gói cục bộ. [Manifest ZIP](statistics/archive_provenance.json) · [Các thành phần do tác giả công bố](https://github.com/VisDrone/VisDrone-Dataset)

## 3. Tính toàn vẹn

| Thành phần | Split | Ảnh/frame | Tệp GT | Dòng hộp GT |
| --- | --- | ---: | ---: | ---: |
| DET | train | 6.471 | 6.471 | 353.550 |
| DET | val | 548 | 548 | 40.169 |
| DET | test-dev | 1.610 | 1.610 | 77.547 |
| DET | test-challenge | 1.580 | 0, GT giữ kín | — |
| MOT | train | 24.201 | 56 | 1.169.359 |
| MOT | val | 2.846 | 7 | 118.127 |
| MOT | test-dev | 6.635 | 17 | 333.700 |

Tổng 43.891 JPEG đọc được. Không có tệp ảnh rỗng, lỗi giải mã trong phép kiểm, tệp GT rỗng/lỗi parse, hoặc tham chiếu ảnh không tồn tại. Mọi ảnh DET có GT đều ghép đúng stem. MOT train có 3 frame không có hàng đối tượng trong tệp sequence. Số ảnh mỗi split DET khớp công bố của tác giả. Tất cả 8.629 TXT DET, 80 TXT MOT và sáu JPEG thuộc ba cặp trùng DET đều khớp CRC32 thành viên ZIP. ZIP DET mirror không có checksum độc lập trong manifest. [Số liệu](statistics/split_summary.csv) · [Đối chiếu ZIP](statistics/archive_provenance.json) · [Bài báo, mục IV-A](https://arxiv.org/html/2001.06303#S4.SS1)

## 4. Annotation

Hai dòng thực tế trong [GT DET train](../../data/VisDrone2019/VisDrone2019-DET-train/annotations/0000002_00005_d_0000014.txt):

~~~text
684,8,273,116,0,0,0,0
708,471,74,33,1,4,0,1
~~~

Dạng `left,top,width,height,score,category,truncation,occlusion`. Tọa độ là `xywh` pixel. Tên TXT ghép theo tên ảnh. Dòng đầu là ignore ID 0, dòng sau là car ID 4 với occlusion 1. Trong GT, score 1 cho dòng dùng để đánh giá và score 0 cho dòng bỏ qua. Truncation 0/1 và occlusion 0/1/2 là mức rời rạc. Không có visibility liên tục hay track ID trong DET. ID 0 là vùng ignore, ID 11 là đối tượng ngoài tập đánh giá. [Định dạng chính thức](https://github.com/VisDrone/VisDrone2018-DET-toolkit#det-submission-format)

MOT thêm `frame_index,target_id` trước tám trường. Ví dụ `1,0,593,43,174,190,0,0,0,0` ở [tệp MOT train](../../data/VisDrone2019/MOT/VisDrone2019-MOT-train/annotations/uav0000013_00000_v.txt) đánh dấu ignore ở frame 1. Frame JPEG tương ứng tên `0000001.jpg`. Kiểm trùng ID áp dụng cho ID đối tượng hoạt động, không tính mã 0 dùng cho vùng ignore.

## 5. Bounding box

Quét 471.266 dòng DET cho kết quả **3 hộp cạnh 0** (0,00064%), 11 dòng lặp tọa độ (0,00233%), 29 cặp IoU ≥ 0,95 (6,15 cặp/100.000 dòng) và 33 hình dạng cực đoan (0,00700%). Không phát hiện cạnh âm, NaN/Inf, sai miền tọa độ chuẩn hóa nghi vấn, hoặc hộp vượt biên. Hai dòng cạnh 0 là ignore và một dòng là car với `611,158,4,0,1,4,0,0`. [CSV DET train](issues/VisDrone2019_DET_train.csv)

Trùng tọa độ có thể có ý nghĩa. Trong mẫu 007, hai dòng 27–28 có cùng hộp 3 × 4 px cho `10 motor` và `2 people`. Chồng lấn giữa nhãn xe/người có thể đúng chính sách, nhưng mức phủ ở kích thước này cần rà thay vì xóa theo tọa độ. Trong mẫu 009, `6 truck` và `7 tricycle` có cùng hộp và cần duyệt theo ảnh. MOT có 34 hộp vượt biên một phần, 1 dòng lặp tọa độ, 48 cặp IoU ≥ 0,95 và không có cạnh 0. [CSV DET test-dev](issues/VisDrone2019_DET_test-dev.csv) · [CSV DET val](issues/VisDrone2019_DET_val.csv) · [CSV MOT train](issues/VisDrone2019_MOT_train.csv) · [CSV MOT test-dev](issues/VisDrone2019_MOT_test-dev.csv)

## 6. Nhãn lớp

Toàn bộ lớp gốc trong DET train. Số ảnh theo lớp đếm một lần cho mỗi ảnh. CSV có cả val, test-dev và MOT.

| ID gốc | Nhãn gốc | Ánh xạ đề xuất | Hộp/dòng | Số ảnh |
| ---: | --- | --- | ---: | ---: |
| 0 | ignored regions | ignore | 8.813 | 2.648 |
| 1 | pedestrian | 0 pedestrian | 79.337 | 5.366 |
| 2 | people | ngoài phạm vi | 27.059 | 3.947 |
| 3 | bicycle | ngoài phạm vi | 10.480 | 2.755 |
| 4 | car | 2 car | 144.867 | 6.133 |
| 5 | van | giữ riêng để xem xét | 24.956 | 4.948 |
| 6 | truck | 4 truck | 12.875 | 3.551 |
| 7 | tricycle | ngoài phạm vi | 4.812 | 1.688 |
| 8 | awning-tricycle | ngoài phạm vi | 3.246 | 1.151 |
| 9 | bus | 3 bus | 5.926 | 2.023 |
| 10 | motor | 1 motorcycle | 29.647 | 4.237 |
| 11 | others | ignore khi đánh giá | 1.532 | 791 |

Không có mã lớp thiếu hoặc không định nghĩa trong DET/MOT quét được. VisDrone tách người đứng/đi bộ khỏi người có tư thế khác. Một số phương tiện đặc thù, như xe nâng hoặc xe bồn, có thể thuộc phạm vi ignore của benchmark. Giữ riêng `people`, `van` và các loại xe ba bánh khi chốt chính sách chung. [Toàn bộ lớp](statistics/class_counts.csv) · [Định nghĩa tác giả](https://arxiv.org/html/2001.06303#S4.SS1)

## 7. Độ đầy đủ của nhãn

Xem **100 mẫu có GT** gồm 36 train, 32 val, 32 test-dev. Có 12 mẫu mang tín hiệu hình học tự động. Mẫu chủ đích gồm ngày/đêm qua các cảnh quan sát được, mật độ, kích thước, occlusion, truncation, ignore, bus/truck/motor và các ca hình học. Nhóm bổ sung chọn theo thứ hạng hash cố định. [Chỉ mục ảnh](samples/VisDrone2019/index.csv) · [Ghi nhận rà soát](issues/review_findings.csv)

- Mẫu 074 có ô tô và xe máy nhìn rõ trong vùng ignore màu tím phía trái. Nhiều xe/người ngoài vùng có hộp riêng. Nếu bỏ dòng ignore khi tạo nhãn YOLO, các đối tượng trong vùng vẫn có thể bị dùng như nền. [074](samples/VisDrone2019/overlay/074.jpg)
- Mẫu 033 có người đi xe được gắn `people`, xe có `motor`; trường hợp này phù hợp chính sách tách pedestrian. Phần nóc xe đỏ sát đáy không có hộp riêng, phù hợp khả năng đối tượng bị cắt biên quá ngưỡng. Mẫu 019 và 021 vẫn đánh dấu một số ô tô bị cây che. [033](samples/VisDrone2019/overlay/033.jpg) · [019](samples/VisDrone2019/overlay/019.jpg)
- Mẫu 021 có một vật thể giống xe nhỏ màu đỏ dưới tấm phủ sáng cạnh dãy xe phải, khoảng `(810,380)`, ngoài vùng ignore và chưa thấy hộp riêng. Chưa đủ chi tiết để phân biệt motorcycle với xe ba bánh, nên đây là một nghi vấn cần duyệt, chưa tính là lỗi thiếu hộp mục tiêu. Hộp car cạnh 0 ở mẫu 003 là lỗi GT đã xác nhận. [021](samples/VisDrone2019/overlay/021.jpg) · [003](samples/VisDrone2019/overlay/003.jpg)

Không có kiểm đếm lại toàn bộ ảnh mục tiêu. Các trường hợp rất xa, che khuất và vùng đông có thể cần người thứ hai kiểm tra tại độ phân giải gốc.

## 8. Phân bố

DET có trung bình 54,61 dòng hộp/ảnh có GT, gồm cả ignore. Có 14.200 dòng score 0 và 3 ảnh train có GT nhưng không có lớp mục tiêu. Độ phân giải train phổ biến nhất là 1400 × 1050 (2.498 ảnh), tiếp theo 1400 × 788 (1.299 ảnh) và 2000 × 1500 (772 ảnh). Tỷ lệ nhỏ/vừa/lớn là 62,34%/32,75%/4,91% trên 457.065 hộp không ignore có cạnh dương. Diện tích dùng pixel nguồn, phân ngưỡng 32² và 96². Trong train có 13.456 dòng truncation 1 và 33.804 dòng occlusion 2, gồm cả dòng ignore trong mẫu số 353.550. Car gấp 24,45 lần bus trong train. [Histogram](statistics/annotations_VisDrone2019_DET_train.json) · [Biểu đồ](visualizations/train_distributions.png)

## 9. Trùng ảnh và leakage

- DET có 2 cặp SHA-256 trùng trong train, 1 cặp trong val. Không có cặp byte trùng qua các split DET. **Cặp 16** trong ảnh đối chiếu cho thấy DET train `0000331_00601_d_0000844.jpg` và test-challenge `0000332_00600_d_0000028.jpg` gần như cùng khung cảnh, cùng bố trí phương tiện và góc quay. Hai file khác SHA-256, dHash bằng nhau. Cặp DET train/val có dHash ≤3 đã xem là hai cảnh khác. [Đối chiếu cặp 16](visualizations/similarity_review_04.jpg) · [Đối chiếu cặp 53](visualizations/similarity_review_11.jpg)
- DET/MOT có 13 ID nguồn trùng theo hai phần đầu tên, bao gồm **6 nguồn qua split**. Đối chiếu ảnh xác nhận cùng cảnh đối với cả sáu trường hợp. Ví dụ `0000182_00000` là DET train/MOT val, `0000201_00000` là DET train/MOT test-dev, `0000289_00001` là DET val/MOT train. Dùng một phần MOT làm train và DET val làm đánh giá có thể làm lặp cảnh. [Cặp 58–70](issues/similarity_review_pairs.csv) · [Ảnh 61–65](visualizations/similarity_review_13.jpg) · [Ảnh 66–70](visualizations/similarity_review_14.jpg)
- MOT không có ảnh byte trùng phát hiện được. dHash ≤3 cho 22.575/24.145, 2.673/2.839 và 6.006/6.618 cặp frame liền kề ở train, val, test-dev. Đây là tương đồng tự nhiên của video. Quy tắc nhóm cần dùng camera/nguồn video và rà cả trường hợp đổi prefix như cặp 16. [Kết quả toàn bộ](statistics/leakage_all.json)

## 10. Giấy phép

Nhà phát hành công bố DET test-dev có GT dùng để công bố bài báo. Trang chính sách của nhóm tác giả ghi mục đích học thuật và CC BY-NC-SA 3.0, nhưng phần bản quyền ghi **VisDrone2021**. Bài báo challenge 2021 cho biết ảnh DET của challenge dùng lại dữ liệu kỳ trước. Điều khoản áp dụng chính xác cho cả archive DET 2019 và MOT 2019, đặc biệt việc phân phối bản chuyển đổi hoặc annotation, **chưa xác minh đầy đủ**. Phạm vi có bằng chứng là nghiên cứu/huấn luyện học thuật và công bố kết quả theo hướng dẫn tác giả, có trích dẫn. [README bản tải](../../data/VisDrone2019/ORIGINAL_README.md) · [Chính sách nhà phát hành](https://aiskyeye.com/data-protection/) · [Bài báo tác giả 2021](https://openaccess.thecvf.com/content/ICCV2021W/VisDrone/papers/Cao_VisDrone-DET2021_The_Vision_Meets_Drone_Object_Detection_Challenge_Results_ICCVW_2021_paper.pdf)

## 11. Vấn đề và mức độ

| Mức | Vấn đề và số lượng | Nguồn gốc, tác động |
| --- | --- | --- |
| CRITICAL nếu ghép DET/MOT theo split có sẵn | 6 nguồn cảnh qua split, có ảnh đối chiếu | Có trong thành phần nguồn. Làm suy yếu đánh giá độc lập nếu trộn MOT train và DET val. |
| HIGH | 1 cặp DET train/test-challenge gần trùng | Nhận dạng theo ảnh, SHA khác. Cần soát nguồn trước đánh giá cuối. |
| HIGH | 14.200 dòng ignore/others trong DET | Chủ đích của benchmark. Thiếu xử lý trong loader/loss có thể tạo negative giả. |
| HIGH | 1 car cạnh 0 và 2 vùng ignore cạnh 0 | TXT khớp ZIP. Không thể dùng hình học nguyên trạng. |
| MEDIUM | 11 dòng lặp tọa độ, 29 cặp IoU cao, 33 hộp cực đoan | Có thể gồm cặp người/xe hợp lệ. Duyệt với chính sách từng lớp. |
| MEDIUM | Car/bus khoảng 24,45×, nhiều vật thể nhỏ | Thiên lệch phân bố nguồn, có thể giảm độ nhạy lớp hiếm và vật thể xa. |

## 12. Phương án xử lý đề xuất

Dùng DET làm nguồn chính sau khi chốt xử lý ignore, loại trừ hình học suy biến ở bản dẫn xuất và rà trường hợp cặp 16 theo quy tắc nguồn. Giữ test-dev làm đánh giá riêng. Chỉ cân nhắc thêm MOT khi đã khóa nhóm nguồn xuyên thành phần, bỏ các nhóm lặp khỏi phép so sánh và thống nhất quy tắc người/xe. Sau phê duyệt, xác nhận ignore hoạt động trong cả gán mẫu/tính loss và đánh giá, nhất là khi dùng nhãn YOLO chuẩn.

## 13. Kết luận chất lượng

**CONDITIONAL PASS.** Bộ cục bộ đầy đủ theo thành phần tải và đọc được. Hình học suy biến ít và lỗi phân chia cảnh có bằng chứng để xử lý.

## 14. Kết luận Detection 5 lớp

**CONDITIONAL PASS.** Có đủ lớp đích. Giữ đúng ignore và ranh giới pedestrian/people/van, đồng thời giải quyết ảnh gần trùng xuyên split trước khi so sánh.

## 15. Giới hạn

GT DET test-challenge không có tại chỗ. Audit trực quan chỉ trên DET và ưu tiên sàng lọc. Chưa định lượng bỏ sót thực sự. Phép tìm dHash cho các gói bổ sung giới hạn bucket lớn, và chỉ có một phần cặp được mở ảnh. Chưa có bằng chứng về giấy phép phân phối lại đúng archive 2019.
