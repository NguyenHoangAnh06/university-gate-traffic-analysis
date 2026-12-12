# Báo cáo chuẩn bị Kaggle Detection

**Ngày 26/11/2026.** Đã đóng gói đầy đủ bản P04 Train/Validation từ local và bộ huấn luyện offline cho M01, M02, M04, M05. Các tệp upload kỹ thuật đã có trên ổ D. CUDA smoke và việc mount thực tế vẫn cần thực hiện trên Kaggle. [Cách upload, chạy và resume](KAGGLE_SETUP_GUIDE.md)

## Audit lượt RetinaNet thực tế

Đọc process PID 2988 chạy `C:/Users/ADMIN/miniconda3/python.exe -u -B -m combined_dataset_retinanet_baseline train --resume`, cấu hình và event log trong `D:/combined_dataset_retinanet_baseline/run/`. Tại 14:55:08 giờ Việt Nam, log ghi epoch 3, ảnh 53.508/75.895, update 51.325, LR 0,000222586. Run ở trạng thái `RUNNING` và ghi recovery ở update 51.300. Đã đối chiếu `configuration.json`, event khởi tạo, `manifest_references.json`, source và danh sách `latest.pt`, `best.pt`, `recovery.pt` tại run. [Entry point M03](combined_dataset_retinanet_baseline/__main__.py) · [Optimizer, sampler, schedule và AMP](p05/pipeline.py)

- M03 dùng P04 release `e32be0bef66e8561af6a94856fa234db33669683bda9044bbba065a040b83b0c`, Natural Sampling có shuffle từ seed theo epoch, toàn bộ thành viên Train mỗi epoch và giữ nhóm cuối. Hai worker, flip ngang 0,5 đồng bộ GT/Ignore và resize giữ tỷ lệ. Bản COCO V1 có SHA-256 bắt đầu `eeacb38b`. Hash khởi tạo run là `f487781c498cbe3dea93bda7fe74839ca2d140b9adb0f2ddeed00f220670847e`. Checkpoint IG03 VisDrone dùng để đánh giá đối chiếu riêng khi M03 hoàn tất. Combined model khởi tạo từ COCO với head năm lớp. [Khởi tạo M03](p05/model.py)
- Cấu hình thực tế là 5 epoch, seed 42, SGD momentum 0,9 và weight decay 0,0001. LR đỉnh 0,0005, warmup tuyến tính 500 updates từ 1% LR, sau đó cosine đến 1% LR. Batch 1 ảnh, accumulation 4 có trọng số theo số ảnh thật trong nhóm, 18.974 optimizer updates mỗi epoch. M03 dùng BF16 và ngưỡng offload matcher 8.000.000 cặp cho RetinaNet. M03 ghi JSONL mỗi 25 updates, W&B offline, recovery mỗi 100 updates, latest và best theo epoch. [Reference đã chép các tham số portable](kaggle_baselines/configs/retinanet_reference.json)
- IG03 loại đóng góp classification của background có tâm thuộc vùng ID 0 hợp lệ theo biên nửa mở. GT, trạng thái matcher ignore và regression foreground được bảo toàn. Evaluator P05 dùng 10.000 BDD Validation và 548 VisDrone Validation, quy tắc Ignore theo hợp vùng ID 0 và bảo vệ GT trước khi trung hòa dự đoán, IoU .50:.05:.95, giới hạn 500 detection/ảnh và điểm Precision/Recall 0,25. Best là trung bình đều mAP50–95 của hai nguồn. [Evaluator P05](p05/evaluation.py)

## So sánh cấu hình năm mô hình

| Model | Weight và head | Đầu vào | Microbatch × accumulation | Effective batch | Updates/epoch |
|---|---|---|---:|---:|---:|
| M01 | ResNet18 ImageNet1K V1, foreground 0–4 và background 5 | Patch 96×96, quét cửa sổ cạnh 32/64/128/256 | 128 × 4 | 512 patch | 2.775 |
| M02 | SSD300-VGG16 COCO V1, foreground 1–5 và background 0 | SSD 300×300 | 1 × 4 | 4 ảnh | 18.974 |
| M03 | RetinaNet-ResNet50-FPN COCO V1, logits 0–4, nền toàn 0 | Short side 800, max long side 1333 | 1 × 4 | 4 ảnh | 18.974 |
| M04 | FCOS-ResNet50-FPN COCO V1, logits 0–4, nền toàn 0 | Short side 800, max long side 1333 | 1 × 4 | 4 ảnh | 18.974 |
| M05 | Faster R-CNN ResNet50-FPN COCO V1, foreground 1–5 và background 0 | Short side 800, max long side 1333 | 1 × 4 | 4 ảnh | 18.974 |

Bốn baseline dùng cùng seed, 5 epoch, SGD, LR, warmup, schedule, flip và chu kỳ log/recovery của M03. M02/M04/M05 dùng thứ tự shuffle giống M03 với seed theo epoch. M01 shuffle ảnh nguồn rồi từng patch trong ảnh để tái sử dụng JPEG decode, duyệt đủ **1.420.679 patch** từ 75.895 ảnh nguồn mỗi epoch. BDD có 844.884 positive và 277.624 negative patch. VisDrone có 272.343 positive và 25.828 negative patch. M01 giữ một crop cho mỗi GT, chỉ lấy cửa sổ âm sau khi loại các giao diện tích dương với GT, vùng Ignore hoặc annotation không chắc chắn. Negative budget, dạng input, effective batch tính theo patch và số updates làm cho quỹ đạo M01 khác detector ảnh dù dùng cùng LR, warmup và số epoch.

Cả năm fine-tune ba tầng cuối của backbone theo cấu trúc model. Với M01 dùng ba stage cuối ResNet18, giữ stem và layer1 cố định. SSD giữ ba tầng VGG cuối theo builder và các feature layer bổ sung của SSD. M02 loại background trước hard-negative mining; M04 giữ stock Focal, GIoU và centerness rồi lọc background point. M05 loại background trước sampler RPN/RoI và giữ mẫu số stock trước khi lọc để loss positive/regression không tăng khi thiếu negative. M03 có cơ chế offload riêng cho matcher RetinaNet. Các khâu resize, anchor hay point assignment, head và batch-norm tuân theo kiến trúc gốc.

Trên Kaggle, BF16 được ưu tiên nếu accelerator hỗ trợ native. FP16 + GradScaler hoặc FP32 là lựa chọn tùy smoke. Khác precision, GPU và kiến trúc có thể ảnh hưởng số học, bộ nhớ và tốc độ. Bốn notebook ghi JSONL + JSON + CSV tại working, dùng report có train loss và thời gian cập nhật theo nhóm, thời gian inference đồng bộ GPU, latency và FPS theo bộ Validation, tổng số tham số và số tham số trainable. Latency đo preprocessing trong model, forward và post-processing sau khi ảnh đã lên GPU. FPS giữa GPU khác nhau không dùng để xếp hạng. Mọi prediction được đưa về 0–4 trước khi chấm. Score 0,001, NMS IoU 0,5, topK 1.000 áp dụng tại stage theo kiến trúc, maxDet 500 và operating score 0,25 được khóa.

## Dataset và kiểm chứng

| Nguồn / split | Ảnh | GT box hợp lệ | Vùng Ignore hợp lệ | Ảnh có Ignore | JPEG byte |
|---|---:|---:|---:|---:|---:|
| BDD100K Train | 69.437 | 844.884 | 0 | 0 | 4.033.389.282 |
| BDD100K Validation | 10.000 | 122.062 | 0 | 0 | 580.351.584 |
| VisDrone2019 Train | 6.458 | 272.343 | 8.803 | 2.643 | 1.546.241.484 |
| VisDrone2019 Validation | 548 | 28.795 | 1.378 | 340 | 81.210.672 |

Ảnh nguồn dưới `C:/Users/ADMIN/Desktop/code/deeplearning/project/data/BDD100K/{train,val}/images` và `C:/Users/ADMIN/Desktop/code/deeplearning/project/data/VisDrone2019/VisDrone2019-DET-{train,val}/images`. Annotation và manifest dùng trực tiếp byte dưới `project/data/processed/detection`, gồm class mapping, schema, source lock, annotation status, vùng ID 0 và metadata ID 11. Toàn bộ 12 tệp metadata khớp build lock và checksum tệp tham chiếu hiện hành. Ảnh từ 576 hàng Train đã loại/cách ly vẫn nằm ngoài membership theo cờ trong manifest gốc. Gói giữ nguyên các hàng để truy xuất provenance. Dataset có 86.443 JPEG, kiểm định đường dẫn tương đối, kích thước, format và SHA-256 khi ghi lẫn đọc lại.

Không có JPEG giống byte trong Train hoặc xuyên Train–Validation. P04 giữ ba cặp trùng byte trong Validation chính thức, hai cặp BDD và một cặp VisDrone. Chúng vẫn nằm nguyên trong ZIP và giữ thứ tự đánh giá. Chi tiết annotation theo lớp, trạng thái, checksum và dung lượng nằm trong `D:/kaggle-baseline-staging/dataset_integrity.json`. Còn khoảng 51,7 GiB trên D và 56,1 GiB trên C trước khi tạo gói. Chỉ tạo một ZIP dataset, ghi trực tiếp từ nguồn; kiểm thử mount mẫu chỉ giải nén một JPEG và metadata cần thiết.

## Bàn giao và dọn staging

| Tệp tuyệt đối | Byte | SHA-256 |
|---|---:|---|
| `D:/kaggle-baseline-staging/detection-dataset.zip` | 6.520.277.617 | `dea1002e3b1181dd53302bcf6c74c159a2d634cf710dff906405fa862d170b63` |
| `D:/kaggle-baseline-staging/detection-training.zip` | 486.732.809 | `404b96457ff3e7f9c6e68ea561dad14c5f186dbddf6069493fd6c8b8a108c22d` |

- **Tạo mới.** Hai ZIP trên, `dataset_integrity.json`, bốn notebook tại `D:/kaggle-baseline-staging/notebooks/`, `PREPARATION_REPORT.md` và bản sao guide trong staging. Trong project tạo `kaggle_baselines/package_dataset.py`, `package_training.py`, `README.md`, `configs/retinanet_reference.json` và bốn notebook tên M01/M02/M04/M05.
- **Cập nhật.** `kaggle_baselines/{data,ignore,models,runtime,train}.py`, bốn config model, kiểm thử `tests/test_kaggle_baselines.py` và `KAGGLE_SETUP_GUIDE.md`. Lệnh đóng gói staging nhiều nguồn cũ đã được thay bằng lệnh tạo một gói dữ liệu local. Source ZIP chứa test, docs nội bộ, các module dùng chung và bốn weight chính thức được kiểm checksum.
- **Giữ.** `kaggle_baselines/windows.py`, `requirements.txt` và `dataset_verification.json` trong project. Tệp JSON lần trước vẫn là hồ sơ kiểm tra read-only.
- **Loại staging đã thay thế.** `D:/kaggle-baseline-staging/baseline-source.zip`, `baseline-source/`, `p04-train-val.zip`, thư mục tạm `offline-weights/`, hai notice đứng riêng `BDD100K-LICENSE.rst` và `VisDrone2019-NOTICE.txt`. Metadata, notice và weight khớp byte trong ZIP thay thế. Tree source cũ khớp bản ZIP cũ và không có tệp bổ sung. Bốn notebook repo `train_sliding_window_resnet18.ipynb`, `train_ssd300_vgg16.ipynb`, `train_fcos_resnet50_fpn.ipynb`, `train_faster_rcnn_resnet50_fpn.ipynb` và `KAGGLE_PREPARATION_REPORT.md` đã được thay bằng tên notebook và báo cáo mới.
- **Bảo vệ.** Dữ liệu ảnh/annotation gốc, P03/P04, manifests, provenance, script download/audit của dự án, source P05 và M03, báo cáo IG01–IG03 ở `D:/deeplearning-p05`, toàn bộ checkpoint/log/kết quả M03, Git và các thay đổi ngoài phạm vi.

## Kiểm thử

| Hạng mục | Kết quả |
|---|---|
| Toàn bộ ảnh và metadata trong ZIP, SHA-256, annotation geometry, mapping, Ignore, duplicate checking | PASS |
| Reader từ mẫu lấy trực tiếp trong ZIP, đường dẫn mount tương đối, source import trong thư mục độc lập, DataLoader và bốn config | PASS trên Windows với cây mount dạng Kaggle |
| CPU pretrained smoke M01/M02/M04/M05 với weights từ cache đã đóng gói, forward, backward, update, inference, P05 evaluator và save/load | PASS, PyTorch 2.7.1 và Torchvision 0.22.1 |
| Unit test Ignore, stock-equivalence khi vùng rỗng, gradient positive/background, regression normalization và flip/resize | PASS |
| Sampler bằng shuffle stock của RetinaNet, resume giữa epoch tại ranh giới accumulation, nhóm ngắn cuối, scheduler, model, optimizer và RNG; shard Evaluation và xuất JSON/CSV | PASS |
| Regression P05, M03 và Kaggle baseline khi ẩn CUDA trong tiến trình test | 26 PASS, 1 skip CUDA |
| ZIP source và bốn weight toàn vẹn, notebook có 11 code cell hợp lệ mỗi file | PASS |
| Upload thực tế, mount Linux/Kaggle, CUDA smoke, FP16/BF16/VRAM, formal Validation và throughput | Chưa thực hiện |

Cần xác nhận điều khoản upload của đúng bản VisDrone2019-DET trước khi chuyển ZIP dữ liệu lên Kaggle. Mọi thao tác hiện tại diễn ra local. Kaggle Dataset chưa được tạo. Lượt RetinaNet tiếp tục chạy trong suốt quá trình chuẩn bị. [Các bước upload, kiểm tra và lưu phiên](KAGGLE_SETUP_GUIDE.md)
