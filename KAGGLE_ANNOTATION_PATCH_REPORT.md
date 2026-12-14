# Điều tra và khôi phục annotation P04 trên Kaggle

**Kết luận.** Bốn annotation multi-member gzip trên local và trong `detection-dataset.zip` còn đầy đủ, khớp SHA-256 với build lock P04 và references của lượt RetinaNet. Với **cả bốn** split, kích thước JSONL Kaggle báo trùng chính xác kích thước giải nén của **member đầu tiên**. Kết quả này phù hợp với việc giải nén khi xử lý upload chỉ xuất member đầu và bỏ các member tiếp theo. Tài liệu Kaggle xác nhận hệ thống giải nén archive khi upload. Chưa truy cập được byte của bốn JSONL trên Kaggle để so SHA-256 hoặc xác định bộ giải nén phía máy chủ. [Xử lý archive của Kaggle](https://www.kaggle.com/docs/datasets)

## Kết quả trên dữ liệu gốc

Đã đọc từng offset và byte length trong manifest P04, giải nén mỗi member độc lập, kiểm tra kết thúc gzip (bao gồm CRC) và ID của bản ghi. Toàn bộ member liên tục từ offset 0 đến hết file. Một member chứa đúng một dòng JSON có newline. Đã đối chiếu cả file gốc, entry trong ZIP và đường dẫn trong `D:/combined_dataset_retinanet_baseline/run/manifest_references.json`.

| Split | GZIP byte gốc và ZIP | Member = bản ghi | Tổng byte sau giải nén | Member đầu sau giải nén | Kaggle báo |
|---|---:|---:|---:|---:|---:|
| BDD100K Train | 169.361.121 | 69.863 | 952.439.342 | 5.637 | 5.637 |
| BDD100K Val | 24.274.955 | 10.000 | 136.465.982 | 23.923 | 23.923 |
| VisDrone Train | 13.535.636 | 6.471 | 81.204.860 | 20.026 | 20.026 |
| VisDrone Val | 1.487.562 | 548 | 9.201.947 | 29.801 | 29.801 |

| Split | BBox có tọa độ toàn file / được chọn | GT hợp lệ toàn file / được chọn | Ignore hợp lệ toàn file / được chọn | Ignore suy biến giữ trong metadata |
|---|---:|---:|---:|---:|
| BDD100K Train | 1.286.871 / 1.280.872 | 849.205 / 844.884 | 0 / 0 | 0 |
| BDD100K Val | 185.526 / 185.526 | 122.062 / 122.062 | 0 / 0 | 0 |
| VisDrone Train | 353.550 / 353.127 | 272.651 / 272.343 | 8.811 / 8.803 | 2 |
| VisDrone Val | 40.169 / 40.169 | 28.795 / 28.795 | 1.378 / 1.378 | 0 |

Cột BBox có tọa độ đếm cả positive, Ignore, lớp ngoài phạm vi và box hình học không hợp lệ có tọa độ. BDD Train có 137 dòng manifest thiếu annotation nên 70.000 dòng manifest tương ứng 69.863 member. Trong membership được duyệt, VisDrone có 2.643 ảnh Train và 340 ảnh Val có Ignore hợp lệ. JSON audit ghi thêm SHA-256, ID ảnh và kích thước member đầu để đối chiếu trực tiếp với các JSONL trên Kaggle khi cần.

| Đường dẫn theo build lock | SHA-256 nguyên bản, trùng local và ZIP |
|---|---|
| `bdd100k/annotations/train.jsonl.gz` | `b2a27e423456f92818663f65bb0641ab3698c41dbe4a37637d7b0c3fc1e2acc3` |
| `bdd100k/annotations/val.jsonl.gz` | `c3375e2ee6d8e63e490c426bf2e303b80a087d335609d031a3e085a86782a381` |
| `visdrone2019/annotations/train.jsonl.gz` | `7994ca01afa439c6aaf521283e0c2e00e8da2ee81cc16899c9a4c8` |
| `visdrone2019/annotations/val.jsonl.gz` | `54624bdb88806c5395a3e14ce70ad55d83f016129f229de01e0c53cd5a12a609` |

## Gói vá và tích hợp

- **`D:/kaggle-baseline-staging/detection-p04-annotation-patch.zip`** có **209.739.472 byte**. SHA-256 là `82140fdde5287ed2f1d7f80ab46e39f4824cf70c5c2383cbcba3ef37dbdc00dd`. Gói gồm bốn `.b64` và `p04-annotation-patch-manifest.json`. Tổng gzip khôi phục là 208.659.274 byte. Gói zip dùng nén ngoài cho Base64 và giữ chính xác byte của member gốc.
- Cell `restore_p04_annotations.py` xác thực build manifest theo `RELEASE`, đối chiếu SHA-256 của manifest patch với hash chuẩn, rồi giải mã theo khối vào tệp tạm. Từng file chỉ vào đường dẫn cuối sau khi đủ byte và đúng SHA-256. Cell gọi `release_files()` gốc trước khi gán `DATASET`. `dataset_root()`, `reader()`, `verify()`, DataLoader và evaluator tiếp tục dùng API cũ.
- Overlay liên kết `images/`, hai thư mục manifest, checksums và metadata đến input hiện có. Cell không ghi vào source mount. Cả bốn notebook dùng slug `traffic-detection-p04`, `traffic-detection-training`, `traffic-detection-p04-patch` và hỗ trợ cây mount theo owner. Bản `detection-training.zip` đã upload vẫn dùng được với cell độc lập hoặc notebook mới. Cấu hình huấn luyện, IG03 và dữ liệu nguồn dùng chung với RetinaNet vẫn giữ đúng bản đã nghiệm thu.

## Kiểm thử

- **PASS** đọc toàn bộ member trong bốn file gốc và phục hồi round trip từ ZIP vá. Từng hash và kích thước khớp P04.
- **PASS** mô phỏng Input theo cây owner Kaggle, tái hiện thiếu gzip từ các JSONL chỉ có member đầu, khôi phục và chạy lại cell.
- **PASS** `release_files()` và `verify()` nguyên bản trên overlay, kiểm đủ SHA-256 của 86.443 JPEG với references của RetinaNet. Reader đọc đúng các offset đầu, giữa, cuối của cả bốn split. DataLoader đọc mẫu bằng cả bốn profile. P05 evaluator nhận record qua entry point Validation SSD.
- **PASS** sửa một ký tự Base64 mà giữ nguyên độ dài trong fixture. Cell dừng vì lỗi SHA-256 và overlay hợp lệ từ lượt trước vẫn đọc được.
- **PASS** cú pháp 12 code cell trong mỗi notebook và `FORMAL_TRAINING = False`.
- **Chờ kiểm tra trên Kaggle** việc ingest `.b64` của bản Private mới và CUDA smoke. Lượt RetinaNet local tiếp tục chạy trong quá trình kiểm tra.

[Hướng dẫn Add Input và chèn cell](KAGGLE_ANNOTATION_PATCH_GUIDE.md)
