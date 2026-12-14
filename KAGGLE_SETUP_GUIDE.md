# Chạy bốn mô hình Detection trên Kaggle

Bốn notebook dùng một Kaggle Dataset ảnh và annotation từ máy local, cùng một Kaggle Dataset chứa source, config và pretrained weights. Có thể tắt Internet trong notebook. Cả bốn mặc định dừng sau khi kiểm dữ liệu và chạy CUDA smoke.

Các notebook cập nhật dùng slug `traffic-detection-p04` và `traffic-detection-training`, cùng input bổ sung `traffic-detection-p04-patch` để khôi phục bốn annotation GZIP theo checksum P04. Với hai input đã upload, thực hiện trực tiếp theo [hướng dẫn vá annotation](KAGGLE_ANNOTATION_PATCH_GUIDE.md).

## 1. Tạo hai Kaggle Dataset

Mở [Kaggle Datasets](https://www.kaggle.com/datasets), chọn **New Dataset** rồi chọn **Local Machine** hoặc kéo thả ZIP. Tạo từng Dataset bên dưới và để **Private** để giữ quyền truy cập theo tài khoản. Kaggle giải nén ZIP và giữ cấu trúc thư mục. Tài liệu Kaggle hiện nêu 200 GB cho mỗi Dataset, 200 GB tổng dung lượng private và tối đa 50 mục cấp cao nhất. [Tài liệu giới hạn và upload](https://www.kaggle.com/docs/datasets)

| Tên hiển thị và slug đề xuất | Tệp local cần upload | Nội dung sau khi giải nén |
|---|---|---|
| Detection Local P04 · `traffic-detection-p04` | `D:/kaggle-baseline-staging/detection-dataset.zip` (6.520.277.617 byte) | `images/{bdd100k,visdrone2019}/{train,val}`, `{bdd100k,visdrone2019}/manifests`, `{bdd100k,visdrone2019}/annotations`, build manifest, class mapping, schema, source lock, checksums và notice |
| Detection Kaggle Training · `traffic-detection-training` | `D:/kaggle-baseline-staging/detection-training.zip` (486.732.809 byte) | Source, config, tests, requirements, bốn notebook và `offline-weights/` |

Gói dữ liệu đã kèm nguyên văn notice BDD100K và ghi công AISKYEYE. BDD100K nêu điều khoản riêng cho phân phối phục vụ học thuật, nghiên cứu và phi lợi nhuận. Trang chính thức VisDrone công bố bản 2019 cho nghiên cứu, nhưng trang nêu CC BY-NC-SA 3.0 đích danh VisDrone2021. Xác nhận điều khoản cho ảnh và annotation của **bản DET 2019** trước khi upload lên Kaggle, kể cả chế độ Private. [Giấy phép BDD100K](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst) · [VisDrone2019](https://aiskyeye.com/iccv2019/) · [Điều khoản AISKYEYE](https://aiskyeye.com/data-protection/)

Trong Data Explorer, kiểm tra gói dữ liệu có `build_manifest.json`, `checksums/dataset_integrity.json` và các file `annotations/*.jsonl.gz` ngay sau khi upload. Bản P04 dùng byte offset vào file gzip. Nếu Kaggle báo thay đổi hoặc cell 5 báo thiếu file hay sai SHA-256, kiểm tra nguyên trạng file trước khi chạy tiếp. Gói training có `kaggle_baselines/train.py` và `offline-weights/checkpoints/`.

## 2. Import và chạy smoke

1. Tạo Notebook mới, chọn **File → Import Notebook** và mở một trong bốn file tại `D:/kaggle-baseline-staging/notebooks/`.

   - `M01_SlidingWindow.ipynb`
   - `M02_SSD300.ipynb`
   - `M04_FCOS.ipynb`
   - `M05_FasterRCNN.ipynb`

2. Chọn **Add Input** và gắn cả `traffic-detection-p04` lẫn `traffic-detection-training` của tài khoản bạn. Dùng Dataset version cố định xuyên các phiên. Nếu slug khác, đặt `DATASET_OVERRIDE` và `SOURCE_OVERRIDE` ở cell 3 theo đường dẫn **Copy path** trong Kaggle. Dataset root là thư mục có `build_manifest.json`. Source root chứa `kaggle_baselines/` và `offline-weights/`.
3. Chọn GPU accelerator trong Settings và dùng image GPU chuẩn. Notebook sử dụng `cuda:0` kể cả khi Kaggle cấp hai T4. Để Internet **Off** nếu muốn. Torch, Torchvision, NumPy và Pillow đã có trong runtime chuẩn. Notebook in phiên bản, kiểm phép NMS CUDA, VRAM và dung lượng. Gói source có SHA-256 từng weight và không cần tải weight khi session khởi tạo. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) · [Runtime Kaggle](https://github.com/Kaggle/docker-python)
4. Chạy tất cả cell với `FORMAL_TRAINING = False`. Các cell kiểm đủ SHA-256 của input, hiển thị cấu hình, xác minh weight rồi chạy một optimizer update thực với bốn microbatch, inference và lưu/nạp checkpoint tạm. Mở `cuda_smoke.json` để xem precision và VRAM. Nếu GPU hỗ trợ BF16 native, chế độ `auto` ưu tiên BF16. T4 thử FP16 + GradScaler trước FP32. P100 dùng FP32 mặc định.

## 3. Chạy formal và lưu kết quả

- Lượt đầu đặt `FORMAL_TRAINING = True`, `PREVIOUS_OUTPUT = None`. Giữ config chung. Có thể đặt `SESSION_UPDATES` để thử một phiên ngắn hoặc đặt `SESSION_MINUTES` với thời gian dự phòng cho khởi tạo, xác minh hash và lưu output. Giới hạn phiên dừng tại ranh giới accumulation. Validation hai nguồn chạy cuối epoch và có thể tiếp tục qua shard ở phiên sau.
- Output nằm dưới `/kaggle/working/<model>`. `latest.pt` lưu khi dừng an toàn, `recovery.pt` cập nhật mỗi 100 optimizer updates và trước Validation, `best.pt` xuất hiện sau epoch được đánh giá đầu tiên. Giữ cả `events.jsonl`, `metrics.csv`, `training_report.json` và thư mục `validation_pending/` nếu có.
- Lưu **Save Version** với output của phiên hiện tại nếu tùy chọn khả dụng hoặc tải toàn bộ output khi session còn hoạt động. Xác nhận các file xuất hiện ở tab **Output** trước khi thoát. **Save & Run All** tạo session khác và thực thi lại notebook. Đặt đúng chế độ và input resume nếu dùng cách này. Có thể lưu output thành Kaggle Dataset riêng tư nếu cần giữ độc lập với notebook. [Lưu và dùng lại Notebook Output](https://www.kaggle.com/docs/notebooks)

## 4. Resume và tải kết quả về local

1. Phiên mới dùng **Add Input** để gắn toàn bộ output của model từ phiên trước. Đặt `PREVIOUS_OUTPUT` vào thư mục đã gắn có các file `.pt`, giữ nguyên cây `validation_pending/` nếu có. Nếu tiếp tục trong chính session đang mở, đặt `PREVIOUS_OUTPUT = WORK`. Giữ thư mục working trống khi nhập output từ mount khác.
2. Giữ source, Dataset version, cấu hình, GPU, Torch/Torchvision, CUDA build và precision khớp checkpoint. Notebook tự chọn file có tiến độ cao nhất. Tiến trình khôi phục sampler, RNG, optimizer, scheduler, AMP scaler và vị trí ngay sau optimizer update đã lưu. Sau khi session bị ngắt đột ngột, tối đa phần kể từ checkpoint khả dụng cần chạy lại. Khi FP16 có gradient không hữu hạn, session báo lỗi và checkpoint an toàn vẫn còn. Cấu hình mới hoặc precision khác dùng lượt formal riêng.
3. Chạy lại đến khi `training_report.json` có `status = "complete"` và `epoch = 5`. Mở notebook version → **Output** → tải thư mục model hoặc từng file về local. Giữ `best.pt` để so sánh và giữ `latest.pt` cùng `recovery.pt` cho khả năng tiếp tục. Dùng `metrics.csv` và `training_report.json` để tổng hợp. Cột FPS và latency phản ánh GPU của phiên và chỉ dùng để ghi nhận đến khi benchmark chung phần cứng.
