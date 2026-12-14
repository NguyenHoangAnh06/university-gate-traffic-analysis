# P04 – Data Standardization

**Trạng thái: `COMPLETED`.** Reader, class mapping và dữ liệu chuẩn hóa trên bản chốt đã qua kiểm thử. [Kết quả kiểm thử](DATA_VALIDATION_REPORT.md)

Hai dataset được chuẩn hóa riêng tại `data/processed/detection/`. Manifest tham chiếu trực tiếp ảnh gốc. Các tọa độ nội bộ là xyxy tuyệt đối theo pixel, giữ số liệu nguồn. VisDrone chuyển từ xywh bằng phép cộng kích thước. Reader xuất tensor RGB float32 trong [0, 1] ở độ phân giải gốc.

## Schema và cách đọc

- Từng dataset có manifest JSONL, annotation JSONL gzip và metadata theo split. Mỗi thành viên gzip lưu một bản ghi và truy cập được từ byte offset và length trong manifest. `source_lock.json` lưu kiểm tra nguồn, `build_manifest.json` lưu hash dẫn xuất.
- Mỗi dòng manifest có ID chuỗi duy nhất và ID số, đường dẫn gốc, kích thước, split, trạng thái và cờ sử dụng, tình trạng GT, checksum, quyết định liên quan và tham chiếu annotation. Chọn `supervised_train` cho huấn luyện, `included_in_split` để tải thành phần đang được sử dụng của một split. Ảnh chờ review có thể vẫn thuộc split. Reader trả `target=None` cho test không có GT công khai.
- Bản ghi annotation có bốn nhóm `positive_annotations`, `ignore_regions`, `other_annotations`, `invalid_annotations`. Mỗi dòng giữ class, ID bản ghi, dữ liệu gốc, vai trò, occlusion và truncation khi có. Manifest toàn kho cho phép truy xuất cả GT của ảnh đã loại hoặc cách ly.
- Schema phân biệt ảnh có GT nhưng không có lớp đích, ảnh có vùng chưa biết, ảnh thiếu GT và test không có GT công khai. Cờ `negative_eligible` chỉ xác nhận negative ở cấp ảnh khi có GT phù hợp. Người triển khai loss cần dùng metadata khi xử lý vùng chưa biết.

[Schema](../../data/processed/detection/dataset_schema.json) · [Class mapping](../../data/processed/detection/class_mapping.json) · [Reader](../../detection_data/dataset.py).

| ID nội bộ | Lớp | BDD100K | VisDrone2019 |
|---:|---|---|---|
| 0 | pedestrian | person | 1 |
| 1 | motorcycle | motor | 10 |
| 2 | car | car | 4 |
| 3 | bus | bus | 9 |
| 4 | truck | truck | 6 |

Rider, people, van, bicycle và tricycle giữ nguyên nhãn nguồn và nằm ngoài 5 lớp mục tiêu. VisDrone ID 11 có metadata riêng.

## Ignore và các ảnh sử dụng

| VisDrone split | Dòng Ignore gốc truy xuất được | Vùng hợp lệ trong tập sử dụng | Ảnh sử dụng có vùng hợp lệ | ID 11 trong tập sử dụng |
|---|---:|---:|---:|---:|
| train | 8.813 | 8.803 | 2.643 | 1.532 |
| val | 1.378 | 1.378 | 340 | 32 |
| test-dev | 2.180 | 2.180 | 533 | 265 |
| test-challenge | — | — | — | — |

Toàn bộ 12.371 dòng ID 0 truy xuất được, gồm hai dòng có chiều cao bằng 0. Tám vùng hợp lệ thuộc các ảnh nằm ngoài train đã chốt vẫn truy xuất được từ bản ghi của các ảnh đó. Các box mục tiêu hợp lệ giao với Ignore vẫn nằm trong positives của ảnh được dùng. Pixel gốc, metadata vùng, GT và cờ đủ điều kiện cung cấp đầu vào chung cho IG01–IG03. Cả ba dùng cùng danh sách ảnh và GT. Chính sách sẽ được lựa chọn sau thực nghiệm trên Validation. `iscrowd` trong target reader có giá trị 0 cho positives. Ignore nằm ở metadata riêng để loss và evaluator sau này áp dụng quy tắc đã chốt. [Kế hoạch thực nghiệm](../../EXPERIMENT_PLAN.md)

## Quy ước năm mô hình

| Mô hình | Nhãn đưa vào head 5 lớp mục tiêu | `num_classes` | Background |
|---|---|---:|---|
| Sliding Window + ResNet18 | 0–4 | 6 | Classifier ID 5 |
| SSD300-VGG16 | 1–5 | 6 | ID 0 |
| RetinaNet-ResNet50-FPN | 0–4 | 5 | Vector đích sigmoid toàn 0 |
| FCOS-ResNet50-FPN | 0–4 | 5 | Vector đích sigmoid toàn 0 |
| Faster R-CNN-ResNet50-FPN | 1–5 | 6 | ID 0 |

Hai head sigmoid được quy ước là head 5 logits của dự án khi triển khai fine-tune. E0 với COCO head gốc sẽ dùng bảng ánh xạ nhãn COCO riêng. Quy ước được đối chiếu với mã nguồn Torchvision 0.22.1 cài tại máy. [SSD](https://github.com/pytorch/vision/blob/v0.22.1/torchvision/models/detection/ssd.py) · [RetinaNet](https://github.com/pytorch/vision/blob/v0.22.1/torchvision/models/detection/retinanet.py) · [FCOS](https://github.com/pytorch/vision/blob/v0.22.1/torchvision/models/detection/fcos.py) · [RoI Heads](https://github.com/pytorch/vision/blob/v0.22.1/torchvision/models/detection/roi_heads.py).

Reader của bốn detector cung cấp tensor ảnh, boxes, labels, ID, area và metadata riêng. `window_context` cung cấp thông tin GT, vùng Ignore, dữ liệu chưa rõ và split để một patch sau này kế thừa split ảnh nguồn. Các cửa sổ negative cần kiểm tra giao với positive và vùng chưa biết theo quy tắc được phê duyệt. Kiểm tra hiện tại ở mức schema và CPU reader. Forward, loss và patch sampling thuộc giai đoạn sau.

## Chạy lại trong thư mục project

```powershell
python -m detection_data.prepare
python -m detection_data.validate
```

Các lệnh dùng cùng Python/PyTorch/Torchvision hiện có và ghi kết quả dẫn xuất dưới `data/processed/detection/` và `reports/data_cleaning/`.
