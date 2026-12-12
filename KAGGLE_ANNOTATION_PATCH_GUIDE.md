# Vá bốn annotation P04 trên Kaggle

Dùng gói `D:/kaggle-baseline-staging/detection-p04-annotation-patch.zip` cùng hai Kaggle Dataset hiện có. Gói vá chứa bốn annotation gốc dưới dạng Base64 và một manifest. Hai Kaggle Dataset đã upload tiếp tục cung cấp JPEG, metadata, source và weights.

1. Trong **Kaggle Datasets → New Dataset → Local Machine**, chọn `detection-p04-annotation-patch.zip`. Đặt slug **`traffic-detection-p04-patch`** và để **Private**. Trong Data Explorer, kiểm tra có bốn file `.b64` và `p04-annotation-patch-manifest.json`. [Cách upload ZIP vào Kaggle](https://www.kaggle.com/docs/datasets)
2. Mở notebook M02 đang dùng. Trong **Add Input**, gắn **`traffic-detection-p04-patch`** của `hoanganhnguyen2208`. Giữ hai input **`traffic-detection-p04`** và **`traffic-detection-training`**. Cây mặc định là `/kaggle/input/datasets/hoanganhnguyen2208/<slug>/`.
3. Mở `D:/kaggle-baseline-staging/restore_p04_annotations.py` và dán **toàn bộ** vào một code cell. Đặt cell ngay sau cell đã xác định `DATASET` và `SOURCE`, trước cell gọi `verify(DATASET, IMAGES)`. Nếu import notebook bản mới từ thư mục `D:/kaggle-baseline-staging/notebooks/`, cell **3a** đã có sẵn, và cả ba slug đã được cập nhật.
4. Giữ `FORMAL_TRAINING = False` rồi chọn **Run All**. Cell 3a in `P04 overlay:` và thông báo bốn checksum đã đạt. Bước 5 vẫn gọi checker cũ, kiểm đủ hash metadata và 86.443 JPEG. Khi mount có tên khác, đặt `PATCH_OVERRIDE` thành đường dẫn thư mục chứa manifest patch và giữ override của dataset hoặc source hiện có.
5. Khi bước 5 đạt, tiếp tục đến CUDA smoke. Bật formal sau khi đã xem kết quả smoke.

Cell ghi khoảng **209 MB** gzip đã khôi phục vào thư mục tạm của session (`/tmp` theo cấu hình Kaggle thông thường). Ảnh, manifest và metadata còn lại được tái sử dụng bằng symbolic link đến các input. `DATASET` được gán lại sau khi bốn hash và toàn bộ metadata đạt kiểm tra. Chạy lại cell hoặc **Run All** sẽ xác minh lại patch. Phiên mới khôi phục lại overlay từ các input. Nếu gặp lỗi SHA-256 hoặc độ dài Base64, kiểm tra đúng phiên bản patch và các file `.b64` trong Input trước khi tiếp tục. Bước 5 phải chạy đầy đủ.

Các file làm việc nằm trong `D:/kaggle-baseline-staging/`. Báo cáo kỹ thuật là `KAGGLE_ANNOTATION_PATCH_REPORT.md`, chi tiết máy đọc được là `p04-annotation-patch-audit.json`.
