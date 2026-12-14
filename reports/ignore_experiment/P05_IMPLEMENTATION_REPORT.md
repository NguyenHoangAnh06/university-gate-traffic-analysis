# P05 — Triển khai và kiểm thử Ignore Experiment

**Sẵn sàng nghiệm thu cấu hình.** Unit tests và smoke test CUDA cho IG01, IG02, IG03 đều PASS. Huấn luyện chính thức và đánh giá toàn bộ 548 ảnh Validation đang chờ phê duyệt cấu hình.

P05 dùng RetinaNet-ResNet50-FPN trên bản VisDrone2019-DET đã khóa, gồm 6.458 ảnh train, 548 ảnh Validation và năm lớp `pedestrian`, `motorcycle`, `car`, `bus`, `truck` theo thứ tự 0–4. SHA-256 manifest là `e32be0bef66e8561af6a94856fa234db33669683bda9044bbba065a040b83b0c`. Pipeline kiểm checksum của class mapping, manifest train/val và annotation tương ứng trước khi chạy.

## Môi trường

| Thành phần | Kết quả |
|---|---|
| Hệ điều hành, Python | Windows 11 build 22621, Python 3.13.12 |
| CPU, RAM | AMD Ryzen 7 7435HS, 8 lõi/16 luồng, khoảng 15,7 GiB RAM |
| GPU | NVIDIA GeForce RTX 4050 Laptop, 6 GiB VRAM, khoảng 4,95 GiB khả dụng lúc kiểm tra |
| CUDA | Driver 581.04, CUDA tối đa do driver báo 13.0. PyTorch dùng runtime 11.8, CUDA khả dụng và torchvision nạp được các toán tử biên dịch. GPU báo hỗ trợ BF16. |
| Thư viện | PyTorch 2.7.1+cu118, Torchvision 0.22.1+cu118. NumPy, Pillow, pytest, W&B và psutil đã có. `pycocotools` và `torchmetrics` vắng mặt. |
| Dung lượng ban đầu | Ổ C còn khoảng 2,4 GiB, ổ D khoảng 59,7 GiB. Cache, log, checkpoint và ảnh kiểm tra nằm dưới `D:\deeplearning-p05`. |

Đã lưu trọng số COCO V1 chính thức vào `D:\deeplearning-p05\cache\checkpoints`. Tệp 136.595.076 byte có SHA-256 `eeacb38b7cec8cf93c57867e05eaab621047f19b0d2ec5accaa405f690da15b7`. Model dùng backbone ResNet50, FPN, anchor generator, regression head và các lớp conv của classification tower từ Torchvision. Lớp logits cuối mới có năm đầu ra mỗi anchor, bias từ prior 0,01 và trọng số sinh theo seed. Background là vector đích toàn 0 của sigmoid Focal Loss. [Torchvision RetinaNet 0.22](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.detection.retinanet_resnet50_fpn.html)

## Pipeline và ba phương án

- **IG01 – Original Baseline.** Đọc ảnh/GT từ `DetectionDataset` đã nghiệm thu. Sử dụng resize, target assignment, Focal Loss và regression loss của Torchvision. Ignore nằm trong metadata.
- **IG02 – Protected Ignore Masking.** Sau flip và resize dùng chung, điền giá trị 0 trong không gian ảnh đã chuẩn hóa, tương ứng RGB mean của Torchvision. Chỉ pixel nằm trọn trong một vùng Ignore ID 0 hợp lệ mới đủ điều kiện mask. Bất kỳ pixel nào giao box GT đều được bảo vệ. Cách raster bảo thủ có thể để lại một dải phân số tại biên vùng. Đặt mask sau nội suy giúp tránh màu mask lan vào GT. Vùng phẳng vẫn có thể tạo tín hiệu biên. Annotation, assignment và loss giữ nguyên.
- **IG03 – Ignore Loss.** Đồng bộ tọa độ vùng ID 0 với flip và resize nội bộ. Sau assignment, chỉ đổi đầu vào classification loss của anchor background có tâm trong vùng nửa mở thành trạng thái bỏ qua có sẵn của Torchvision. Positive và matcher-ignore giữ nguyên. Regression dùng trực tiếp assignment gốc. Hàm Focal Loss và mẫu số chuẩn hóa giữ nguyên. Hai chế độ chỉ dùng ID 0 có hình học hợp lệ. Metadata ID 11 và Ignore suy biến vẫn truy xuất từ dữ liệu chuẩn hóa.

Ở kích thước 800/1333, lượt smoke CUDA đầu tiên thiếu bộ nhớ tại ma trận IoU của ảnh đông đối tượng. Cả ba chế độ dùng chung giới hạn 8 triệu cặp GT–anchor trên GPU. Với ảnh vượt ngưỡng, pipeline tính cùng ma trận bằng `torchvision.ops.box_iou` FP32 theo khối trên CPU, chạy cùng `Matcher` và trả chỉ số về GPU. Cơ chế này giữ đầy đủ GT, anchor và quy tắc low-quality match. Log đếm số ảnh dùng CPU để diễn giải thời gian.

Sampler, flip, optimizer, scheduler và logging dùng chung. Mỗi tổ hợp phương án/seed có run riêng, khởi tạo mới từ cùng trọng số COCO và cùng head mới cho seed tương ứng. Checkpoint lưu model, optimizer, scheduler, scaler, RNG, lượt cập nhật, best score và nhận dạng dữ liệu/cấu hình. `--resume` tiếp tục từ epoch đã lưu. JSONL ghi loss, learning rate, số anchor, tỷ lệ mask, thời gian, đỉnh bộ nhớ CUDA, chỉ số Validation và đường dẫn checkpoint. W&B mặc định tắt, có tùy chọn offline.

## Evaluator chung

Evaluator đọc ảnh Validation nguyên bản, GT và vùng ID 0. Dùng prediction theo score giảm dần, thứ tự ID ảnh và thứ tự prediction gốc khi đồng điểm. Với từng lớp và IoU, ưu tiên ghép GT hợp lệ vào TP một-một. Prediction chưa ghép được trung hòa khi IoA với hợp vùng Ignore đạt ít nhất 0,5 và IoU với **mọi GT hợp lệ** đều dưới ngưỡng đang chấm. Nhờ đó prediction sai lớp hoặc trùng trên GT vẫn bị tính FP trong đánh giá toàn cỡ. ID 11 giữ vai trò metadata.

AP dùng nội suy 101 mức recall. mAP50–95 lấy trung bình qua lớp có GT và 10 ngưỡng IoU từ 0,50 đến 0,95. mAP50, AP75, AP từng lớp và AP theo diện tích nguồn đều được báo cáo. Small dưới 32² pixel², medium từ 32² đến dưới 96² và large từ 96² trở lên. Precision và recall là micro-average ở IoU 0,50, confidence ≥ 0,25 và loại prediction đã được trung hòa. Log tách kết quả toàn bộ, có Ignore và không có Ignore. Cấu hình inference chung dùng ngưỡng score 0,001, NMS 0,5, tối đa 1.000 ứng viên trên mỗi tầng FPN trước NMS và 500 detection mỗi ảnh sau NMS. Ảnh Validation đông nhất có 280 box mục tiêu hợp lệ.

Đây là giao thức năm lớp của dự án. Đối chiếu không có Ignore dùng mã matching và AP chính thức của COCOeval, với phần bbox IoU từ Torchvision, các bin kích thước và giới hạn detection đồng nhất. Mã COCOeval tham chiếu được lưu trên ổ D và kiểm checksum trước khi chạy fixture. [COCOeval](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)

## Kết quả kiểm thử

`pytest` trả **16 passed**. Smoke test dùng RTX 4050, AMP BF16, resize 800/1333 và hai DataLoader worker. Mỗi phương án chạy forward/backward tổng hợp, một optimizer update qua bốn ảnh train thực, inference/evaluation trên hai ảnh Validation thực, lưu và khôi phục checkpoint rồi thực hiện update thứ hai. Mẫu gồm ảnh có tới 852 box train hợp lệ và ảnh không có GT mục tiêu. Cả ba có cùng hash khởi tạo `f487781c498cbe3dea93bda7fe74839ca2d140b9adb0f2ddeed00f220670847e`, cùng 5.573 positive, 765.864 background và 2.059 anchor matcher-ignore ở lượt bốn ảnh. Ba ảnh dùng matching CPU trong mỗi phương án.

| Kiểm thử | Trạng thái | Kết quả |
|---|---|---|
| IG01, forward, backward, optimizer, evaluation, checkpoint và resume | PASS | Hai update kỹ thuật. Lượt bốn ảnh mất 13,21 giây, đỉnh CUDA allocated 1,20 GiB. |
| IG02, bảo toàn GT/pixel và smoke CUDA | PASS | Đúng tập pixel được phép mask trong fixture, sai số 0 ở GT và vùng ngoài mask, kể cả sau flip/resize. Mask 6.333 pixel (0,158%) ở lượt bốn ảnh. Thời gian 12,62 giây, đỉnh 1,32 GiB. |
| IG03, Focal Loss/gradient và smoke CUDA | PASS | Gradient trực tiếp tại background bị ignore bằng 0. Gradient ở vị trí còn lại, regression và loss/gradient khi vùng rỗng khớp chuẩn stock trong fixture với `atol=rtol=0`. Loss hữu hạn khi không có positive hoặc không còn background hợp lệ. Loại 1.419 background (0,185%) ở lượt bốn ảnh. Thời gian 14,19 giây, đỉnh 1,69 GiB. |
| Matching CPU và CUDA | PASS | Kết quả gán giống từng chỉ số ở fixture các ngưỡng, low-quality tie và fixture chạy CUDA autocast BF16 gồm 32 GT × 4.096 anchor. |
| Evaluator năm lớp | PASS | TP, FP, FN, sai lớp, detection lặp, IoA hợp vùng có phần giao, GT nằm trong vùng, ảnh rỗng và fixture 320 đối tượng. mAP/AP50/AP75/AP theo cỡ khớp COCOeval khi vô hiệu Ignore ở fixture với sai số tối đa cho phép `1e-12`. |
| Logging local, W&B offline | PASS | JSONL cho cả ba smoke run. Một thử nghiệm W&B 0.26.1 offline lưu cục bộ trên D, không đăng nhập. |
| Trọn một epoch, toàn bộ 548 ảnh Validation và 12 epoch formal | NOT_TESTED | Smoke chỉ kiểm tra kỹ thuật, chưa có số liệu để xếp hạng phương án. |

Các số phần trăm và thời gian trong bảng chỉ mô tả bốn ảnh smoke. Checkpoint kỹ thuật được xóa sau khi xác minh resume và chỉ log được giữ. [Kết quả smoke và log trên ổ D](/D:/deeplearning-p05/smoke/20261124T102720686445Z/smoke.json) · [Minh họa 1](/D:/deeplearning-p05/smoke/20261124T102720686445Z/0000002_00005_d_0000014-before-after.jpg) · [Minh họa 2](/D:/deeplearning-p05/smoke/20261124T102720686445Z/0000059_01886_d_0000114-before-after.jpg) · [Minh họa 3](/D:/deeplearning-p05/smoke/20261124T102720686445Z/9999955_00000_d_0000352-before-after.jpg)

## Cấu hình huấn luyện đề xuất

| Tham số | Giá trị | Lý do |
|---|---|---|
| Epochs | 12 | Ngân sách chung ban đầu, 19.380 optimizer updates mỗi lần chạy. |
| Input resolution | Cạnh ngắn 800, cạnh dài tối đa 1.333 | Giữ chi tiết vật thể nhỏ. Ảnh dày GT dùng matching CPU khi vượt giới hạn. |
| Batch size / gradient accumulation | 1 / 4 | Giới hạn activation trên RTX 4050. |
| Effective batch size | 4, nhóm cuối epoch có 2 ảnh | Dùng đủ 6.458 ảnh, cân loss theo số ảnh thực tế. |
| Learning rate | 0,0025 | Mức khởi điểm chung cho batch hiệu dụng 4. |
| Optimizer / weight decay | SGD, momentum 0,9 / 0,0001 | Cấu hình chung, giữ cùng quy tắc cập nhật. |
| LR scheduler / warmup | Cosine tới 1% LR gốc / 500 updates tuyến tính | Tăng LR đầu run và giảm dần theo số update. |
| AMP | BF16 cho train, FP32 cho inference Validation | Tiết kiệm bộ nhớ và giữ chung inference. |
| Backbone freezing | 3 stage cuối trainable, theo Torchvision | Giảm VRAM và giữ đặc trưng sớm pretrained. |
| Data augmentation | Horizontal flip 0,5 | Biến đổi chung, GT và vùng Ignore cùng tọa độ. |
| Number of workers | 2 | Chuẩn bị ảnh song song trên Windows. |
| Seeds | 42, 43, 44 | Dùng các seed tương ứng cho cả ba. Có thể bắt đầu bằng ba run seed 42 trước. |
| Checkpoint | Mỗi epoch, giữ latest và best | Best theo mAP50–95 Validation cao nhất, hòa giữ epoch sớm hơn. |

## Tệp triển khai và lệnh

| Tệp | Vai trò |
|---|---|
| [p05/model.py](../../p05/model.py) | RetinaNet, protected masking, Ignore Loss và giới hạn bộ nhớ matching. |
| [p05/evaluation.py](../../p05/evaluation.py) | Evaluator năm lớp dùng chung. |
| [p05/pipeline.py](../../p05/pipeline.py) | Pipeline train/validation, checkpoint, resume và logging. |
| [p05/config.json](../../p05/config.json) | Một cấu hình chung cho ba phương án. |
| [p05/smoke.py](../../p05/smoke.py) và [tests/test_p05.py](../../tests/test_p05.py) | Smoke test, ảnh minh họa và unit tests. |

Chạy từ thư mục `project` bằng Python của môi trường hiện tại.

```powershell
python -B -m pytest -q -p no:cacheprovider tests/test_p05.py
python -B -m p05.smoke --device cuda
```

Sau khi phê duyệt cấu hình, có thể chạy mỗi phương án với seed tương ứng. Kết quả lưu dưới `D:\deeplearning-p05\runs`.

```powershell
python -B -m p05.pipeline IG01 --seed 42 --approved
python -B -m p05.pipeline IG02 --seed 42 --approved
python -B -m p05.pipeline IG03 --seed 42 --approved
python -B -m p05.pipeline IG03 --seed 42 --approved --resume
```

Thêm `--wandb-offline` để bật W&B offline. Trước khi chạy chính thức, cần phê duyệt cấu hình 800/1333 với matching CPU cho ảnh đông, ngân sách 12 epoch và lịch chạy seed 42 trước hay đủ ba seed.

Trong smoke test, Windows vẫn dùng pagefile trên ổ C. Dung lượng C từng xuống khoảng 127 MiB, sau bộ kiểm thử CUDA còn khoảng 8,2 GiB. Không đổi cấu hình pagefile. Tệp tạm của pipeline, checkpoint và log được đặt trên D, còn dung lượng C vẫn là biến vận hành cần kiểm trước khi chạy dài. Chưa đo RAM, VRAM hoặc thời gian trên một epoch đầy đủ.
