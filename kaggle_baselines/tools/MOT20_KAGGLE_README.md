# MOT20 S5 trên Kaggle

Gói độc lập `traffic-detection-mot20-s5.zip` dùng JPEG gốc từ bốn sequence MOT20 có ground truth. Train gồm MOT20-03 và MOT20-05. Validation gồm MOT20-01 và MOT20-02. Mỗi sequence lấy frame 1, 6, 11… Validation dành cho pedestrian.

## Upload private

Trong Kaggle Datasets, tạo dataset **Private** với slug `traffic-detection-mot20-s5` từ ZIP. Sau khi Kaggle giải nén ZIP, kiểm tra thấy `mot20/annotations/train.jsonl.b64`, `mot20/annotations/val.jsonl.b64`, `mot20/manifests/` và `images/mot20/`. Sau đó gắn MOT20 cùng các Kaggle Input P04, patch P04 và source huấn luyện tương ứng. [Tài liệu upload Kaggle](https://www.kaggle.com/docs/datasets)

Base64 giữ nguyên byte của gzip nhiều member dùng cho truy cập theo offset. P04 từng gặp sự cố khi Kaggle tự giải nén gzip và chỉ giữ member đầu. Helper kiểm tra SHA-256 trước khi thay thế file trong thư mục làm việc.

## Mở dataset ở chế độ đọc

Chạy sau khi đã thêm source huấn luyện P04 vào Python path. Đặt `mount` thành thư mục có `build_manifest.json` trong Kaggle Input, ví dụ với layout theo owner.

```python
from pathlib import Path
import runpy
from detection_data.dataset import DetectionDataset

mount = Path("/kaggle/input/datasets/<owner>/traffic-detection-mot20-s5")
restore = runpy.run_path(str(mount / "restore_mot20_annotations.py"))["restore"]
overlay = restore(mount, Path("/kaggle/working/mot20-restored"))

train_mot20 = DetectionDataset("mot20", "train", "fasterrcnn_resnet50_fpn", overlay, mount)
val_mot20 = DetectionDataset("mot20", "val", "fasterrcnn_resnet50_fpn", overlay, mount)
image, target, metadata = train_mot20[0]
print(len(train_mot20), len(val_mot20), image.shape, target["labels"].unique())
print(len(metadata["annotations"]["ignore_regions"]))
```

Kết quả dự kiến gồm 1.144 ảnh train và 643 ảnh validation. Loader dùng mapping P04 pedestrian ID 0, Faster R-CNN dùng nhãn 1. `prepare_batch` của `kaggle_baselines.models` lấy `ignore_regions` từ metadata và chuyển thành `ignore_boxes` cho IG03. Với bản staging cục bộ đã có gzip chuẩn, truyền cùng thư mục dataset cho cả `processed_root` và `project_root`.

## Tích hợp huấn luyện và đánh giá

- Mở riêng P04 và MOT20 vì mỗi Kaggle Input có root riêng. Khi có loss hỗ trợ supervision theo nguồn, có thể kết hợp dataset qua `ConcatDataset` và đọc `annotated_class_ids` từ metadata. `included_in_split` mở bản ghi cho tác vụ pedestrian. `supervised_train=false` trên MOT20 biểu thị thiếu supervision đầy đủ theo quy ước P04, kể cả ở split train.
- Cần cơ chế partial-label cho RoI classifier và xử lý objectness RPN trên vùng có thể chứa xe chưa gán nhãn. Một phương án là dùng nhánh pedestrian riêng cho MOT20, dùng RoI một lớp và xử lý RPN theo nguồn hoặc đóng băng RPN trong lượt này, rồi kiểm tra số liệu năm lớp trên P04. Phương án khác là bổ sung nhãn xe đầy đủ. IG03 hiện chỉ bỏ một số background có tâm nằm trong vùng ignore.
- Chạy P05 trên validation MOT20 riêng. Lọc dự đoán về nhãn pedestrian 1 và chuyển về ID 0 trước `image_record`. Giữ `ignore_regions` và theo dõi giới hạn dự đoán trên mỗi ảnh trong cảnh đông. Báo AP, precision và recall pedestrian riêng, bên cạnh mAP năm lớp của P04.
- MOT20 có miền ảnh đông người và ánh sáng khác P04. Split S5 giữ nguyên phân chia theo sequence đã quy định.

## Cấu trúc và kiểm tra byte

| Thành phần | Nội dung |
| --- | --- |
| `images/mot20/{train,val}` | JPEG byte gốc, tên gồm sequence và frame |
| `mot20/manifests/{train,val}.jsonl` | ID, kích thước, SHA-256 ảnh, provenance và index annotation |
| `mot20/annotations/{train,val}.jsonl.gz` | Annotation theo định dạng P04, gồm positive và ignore. Trong ZIP, hai tệp này ở dạng `.jsonl.b64` |
| `class_mapping.json`, `dataset_schema.json`, `dataset_metadata.json` | Mapping, tọa độ và phạm vi supervision |
| `source_lock.json`, `build_manifest.json`, `checksums/dataset_integrity.json`, `SHA256SUMS.txt` | Nguồn và checksum bộ dữ liệu sau phục hồi |
| `AUDIT.md`, `statistics.json`, `cleaning_log.csv` | Audit và log theo sequence, frame và dòng GT |

`ZIP.sha256`, `KAGGLE_SHA256SUMS.txt`, `test_results.json` và thư mục `visualizations/` được tạo cạnh ZIP để kiểm tra cục bộ. `KAGGLE_SHA256SUMS.txt` xác thực tệp upload trước phục hồi.

## Tái lập cục bộ

Từ thư mục `project`, trong môi trường Python có Pillow, NumPy, PyTorch và Torchvision tương thích, chạy lệnh dưới đây với một thư mục output mới. P04 tham chiếu mặc định là `data/processed/detection`.

```powershell
python -B -m kaggle_baselines.tools.prepare_mot20 --raw data/MOT20 --output D:/kaggle-mot20-staging-rebuild
```

## Nguồn và giấy phép

MOT20 do Patrick Dendorfer, Hamid Rezatofighi, Anton Milan, Javen Shi, Daniel Cremers, Ian Reid, Stefan Roth, Konrad Schindler và Laura Leal-Taixé công bố. Bản S5 chọn frame và chuyển annotation sang format P04, với ảnh JPEG gốc. Gói dành cho nghiên cứu phi thương mại và sử dụng giấy phép CC BY-NC-SA 3.0. Giữ attribution và cùng giấy phép khi phân phối bản dẫn xuất. [MOT20](https://arxiv.org/abs/2003.09003) · [MOTChallenge](https://motchallenge.net/data/MOT20/) · [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)
