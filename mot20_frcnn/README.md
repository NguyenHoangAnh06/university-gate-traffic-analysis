# Faster R-CNN với MOT20 S5

Source `mot20-frcnn-positive-only-v1` bổ sung supervision theo từng ảnh và chạy song song với source baseline hiện có. Gói chỉ chứa code, config, test và checksum. Dùng lại ảnh, patch annotation P04 và COCO weights đã có trên Kaggle.

## Điểm tạo negative supervision

1. `detection_data/dataset.py` đưa `positive_annotations` vào target Torchvision. Các vùng ignore nằm trong metadata. Trên MOT20, target chỉ chứa pedestrian và không mô tả độ phủ nhãn xe. `p05.pipeline.prepared_batch` đưa vùng ignore vào `ignore_boxes` và giữ tọa độ đồng bộ khi flip hoặc resize.
2. Trong Torchvision, `RegionProposalNetwork.assign_targets_to_anchors` gán label 0 cho matcher background, gồm anchor có IoU thấp với toàn bộ GT hiện có hoặc anchor trên ảnh GT rỗng. `compute_loss` lấy mẫu những anchor này để tính BCE objectness với đích 0. Anchor bám sát xe không gán nhãn có thể rơi đúng vào tập đó. Low-quality matching vẫn cho một số anchor positive dựa trên GT pedestrian. [Torchvision RPN v0.26.0](https://github.com/pytorch/vision/blob/v0.26.0/torchvision/models/detection/rpn.py)
3. `RoIHeads.assign_targets_to_proposals` gán proposal không khớp GT vào lớp background 0. `fastrcnn_loss` đưa proposal đó vào cross-entropy cho head gồm background và năm lớp. Với đích 0, gradient hạ logit của lớp xe cho proposal có thể chứa xe. Regression ở cả hai tầng dùng mẫu positive. Proposal vẫn được RPN sinh ra cho inference và giai đoạn matching. [Torchvision RoI Heads v0.26.0](https://github.com/pytorch/vision/blob/v0.26.0/torchvision/models/detection/roi_heads.py)
4. `kaggle_baselines/ignore.py` chuyển background có tâm nằm trong vùng ignore thành trạng thái bị sampler bỏ qua. Matcher foreground được bảo vệ. Xe không gán nhãn nằm ngoài vùng đó vẫn có thể tạo negative ở cả hai tầng trong đường V2 cũ.

## Các phương án

| Phương án | Tín hiệu giữ được | Giới hạn và tương thích với IG03 |
| --- | --- | --- |
| Positive-only theo ảnh | Objectness, phân loại pedestrian và regression của positive | Loại toàn bộ background của MOT20, kể cả nền thật. Giữ nguyên IG03 và background P04. Dùng chính sách này trong V1 của gói mới. |
| Bổ sung nhãn xe đầy đủ | Positive và background của cả năm lớp | Cho phép dùng loss baseline. Cần audit độ phủ xe, nguồn lực gán nhãn và bản dataset khác. IG03 vẫn dùng cho vùng mơ hồ. |
| Teacher/pseudo-label hoặc vùng nghi có xe | Có thể giữ một phần negative hữu ích | Teacher bỏ sót sẽ để lại negative sai. Pseudo-label sai cũng có thể tạo false positive. Cần benchmark và checksum teacher riêng. Có thể kết hợp vùng teacher với IG03 sau khi đánh giá. |
| Head pedestrian riêng hoặc loss theo lớp | Tách một phần gradient giữa các nhiệm vụ | Phải thiết kế thêm chính sách RPN vì objectness không có lớp. Cần kiểm thử calibration, checkpoint và evaluator với hai head. IG03 theo hình học vẫn có thể giữ. |
| Chỉ đóng băng RPN | Tránh ghi đè objectness RPN | Background RoI vẫn gây negative supervision. Giảm khả năng thích nghi proposal với cảnh đông. |

## Chính sách loss và normalization

`prepare_batch` nhận diện `metadata["image"]["dataset"]` và kiểm tra phạm vi nhãn MOT20. Cờ theo ảnh đi qua transform tới cả hai head. RPN và RoI tiếp tục gọi matcher và sampler IG03. Sau sampling chỉ background của MOT20 bị loại khỏi BCE và cross-entropy. Positive của mọi nguồn vẫn tham gia loss và regression. RoI softmax sáu nhãn vẫn tạo gradient cạnh tranh trên một proposal mang nhãn pedestrian, kể cả ở logit lớp xe. Điều này khác gradient background trên một proposal chứa xe chưa có nhãn.

Mẫu số cho từng head là số mẫu stock trước IG03 khi adapter V2 có ghi mẫu số đó. Trường hợp còn lại dùng số mẫu IG03 đã chọn, tính trước khi bỏ background MOT20, chặn dưới ở 1. Cả classification và regression dùng cùng mẫu số của head. Ví dụ 1 positive và 2 background MOT20 với logit objectness bằng 0 cho gradient của positive là −0,5/3, hai background là 0. Việc chia theo số positive còn lại sẽ cho −0,5. Nhánh chỉ có P04 gọi thẳng implementation IG03 cũ. Batch MOT20 rỗng trả loss bằng 0 có liên kết autograd để các rank có thể cùng backward. SGD momentum và weight decay vẫn có thể làm tham số dịch chuyển trong một bước có gradient dữ liệu bằng 0.

AMP Recovery V2 được tái sử dụng. Với DDP, các rank đồng thuận về loss hữu hạn trước backward và dùng cùng trạng thái GradScaler. DDP đồng bộ gradient đã scale, kể cả overflow được chèn ở một rank trong test. Microbatch giữ nguyên mẫu số cục bộ. Accumulation và DDP lấy trung bình có trọng số theo số ảnh nên hai rank với nhóm cuối 8 và 7 ảnh vẫn giữ tỷ lệ theo số ảnh. Dùng cả 77.039 ảnh train mỗi epoch, mỗi ảnh một lần.

## Manifest và đánh giá

P04 và MOT20 được mở bằng các loader riêng rồi ghép train qua `ConcatDataset`. Từng nguồn giữ đường dẫn ảnh, ID và byte offset annotation. Preflight kiểm tra checksums, mapping, số ảnh và ID giao nhau. P04 validation gồm 10.000 ảnh BDD100K và 548 ảnh VisDrone; lựa chọn checkpoint dựa trên trung bình mAP50–95 năm lớp của hai nguồn như baseline. MOT20 validation chạy riêng trên 643 ảnh, lọc dự đoán về pedestrian trước khi tính metric P05. Giới hạn 500 detection của detector vẫn áp dụng trước lớp lọc này, vì vậy các dự đoán xe có thể chiếm một phần ngân sách ở cảnh đông. CampusFlow nằm ngoài đường train, validation và chọn checkpoint.

## Smoke test trên Kaggle

Gắn `traffic-detection-p04`, `traffic-detection-p04-patch`, `traffic-detection-mot20-s5`, source mới và input source/weights AMP Recovery hiện có. Mở shell ở root source mới có `MOT20_FRCNN_SOURCE.json`. Các biến dưới đây là đường dẫn tới đúng root sau khi Kaggle giải nén. `WEIGHTS` trỏ tới `offline-weights` có `sha256.json` và thư mục `checkpoints`.

```bash
torchrun --standalone --nproc_per_node=2 -m mot20_frcnn.smoke \
  --p04 "$P04" --patch "$P04_PATCH" --mot20 "$MOT20" \
  --weights "$WEIGHTS" --scratch /kaggle/working/mot20-preflight \
  --report /kaggle/working/mot20-frcnn-ddp-smoke.json
```

Smoke dùng hai rank, batch 4/GPU, accumulation 2/GPU, FP16 và kích thước 800/1333 của M05. Mỗi rank đọc dữ liệu thật, gồm frame MOT20 mật độ cao. Tiến trình chỉ thực hiện một cập nhật và xác nhận checksum tham số giữa hai rank. Có thể thêm `--verify-only` để kiểm mount mà không chạy update. Nếu có root chứa source V6 cũ, truyền `--v6-source` để đối chiếu bốn tệp được pin từ log Kaggle.

Profile production giữ LR 0,0005, batch 4/GPU, accumulation 2/GPU, 5 epoch và các thiết lập M05 trong config khóa. Với 77.039 ảnh, tổng số cập nhật là 24.075. Entry point có tùy chọn `--train-output` cho phiên production sau kiểm thử; đường dẫn output mới và checkpoint mang identity của bản kết hợp. Smoke hiện tại tập trung vào tương thích loss, phiên bản dữ liệu và runtime.

## Tái chạy test cục bộ

Từ root source với PyTorch và Torchvision tương thích, chạy `python -B -m pytest -q tests/test_mot20_partial.py tests/test_mot20_mount.py`. Test mount yêu cầu `MOT20_REAL_PROJECT` trỏ tới project có P04 gốc và `MOT20_REAL_ZIP` trỏ tới ZIP MOT20 đã audit. Test tự tạo bản patch mô phỏng, phục hồi và đối chiếu SHA-256 với release P04. Test gradient chạy trên CPU, test AMP/DDP hai rank dùng Gloo, test AMP FP16 Faster R-CNN chạy khi có CUDA.
