# Dùng AMP recovery trên Kaggle

## Lượt mới M01, M04 và M05

1. Upload `D:/kaggle-baseline-staging/detection-training-amp-recovery.zip` vào **một Kaggle Dataset mới** với slug **`traffic-detection-training-amp-recovery`**. Giữ Dataset source **`traffic-detection-training`** và version đang gắn với M02. [Tạo Kaggle Dataset](https://www.kaggle.com/docs/datasets)
2. Import notebook tương ứng từ `D:/kaggle-baseline-staging/notebooks-amp-recovery/`. Gắn ba input **`traffic-detection-p04`**, **`traffic-detection-p04-patch`** và **`traffic-detection-training-amp-recovery`**. Cell source tìm `kaggle_baselines/amp_recovery.py` trong mount mới.
3. Giữ `FORMAL_TRAINING = False`. Trên T4, `PRECISION_MODE = "auto"` chọn FP16. Có thể chọn `"fp16"` rõ ràng. GPU có BF16 native dùng BF16 khi chọn `auto`. Nếu smoke lỗi, notebook báo lỗi và giữ precision đã chọn.
4. Bật `RUN_AMP_CUDA_PROBE = True` trong cell smoke để chạy kiểm thử overflow có chủ đích trên CUDA. Probe dùng mô hình tuyến tính nhỏ, thực hiện FP16 autocast và một optimizer update được phát lại sau hai lần giảm scale. Kết quả nằm trong `amp_cuda_probe.json`. Tiếp theo cell chạy smoke trên model thực với batch và accumulation của model đó.
5. Bật formal sau khi smoke đạt. Khi resume, gắn output của chính lượt v2 và giữ đúng version source, precision và runtime đã dùng. `events.jsonl` ghi chi tiết `amp_overflow`, `amp_retry`, `amp_recovered`, `amp_stop`; `training_report.json` ghi số overflow, retry, nhóm phục hồi và lý do dừng.

## Nếu M02 v1 lặp lại cùng lỗi

Dùng chính notebook M02, version **`traffic-detection-training`** và runtime đã tạo checkpoint. Khi log vẫn cho thấy forward loss hữu hạn, lỗi xảy ra ở gradient accumulation FP16 và checkpoint tin cậy có scale lớn hơn 1.024, có thể áp dụng lại cách phục hồi đã thành công. Tạo bản checkpoint mới với `scale = 1024` và `_growth_tracker = 0`. Báo cáo dùng hai giá trị này như biện pháp khôi phục thủ công đã quan sát ở M02.

Dừng phiên đã báo lỗi và lấy đường dẫn đến checkpoint tin cậy từ input output đã lưu. Cell sau chỉ dành cho M02 đang dùng **source v1**, sau khi đã import source v1. Thay đường dẫn ví dụ rồi chạy cell trước bước cấu hình resume. Nó tạo một thư mục tạm riêng, giữ phụ liệu resume của lượt cũ và in giá trị `PREVIOUS_OUTPUT`.

```python
import shutil
import tempfile
from pathlib import Path

from kaggle_baselines.runtime import load, save

original = Path("/kaggle/input/CHANGE_ME/ssd300_vgg16/recovery.pt")
state = load(original)  # Chỉ dùng checkpoint do chính notebook của bạn tạo.
assert state["identity"]["model"] == "ssd300_vgg16"
assert state["identity"]["precision"] == "fp16"
assert state["scaler"]["scale"] > 1024
print("Checkpoint:", state["sampler"], "updates:", state["progress"]["updates"])
print("Old scaler:", state["scaler"])
repaired = Path(tempfile.mkdtemp(prefix="ssd-v1-fp16-reset-"))
for filename in ("best.pt", "events.jsonl"):
    source = original.parent / filename
    if source.is_file():
        shutil.copy2(source, repaired / filename)
pending = original.parent / "validation_pending"
if pending.is_dir():
    shutil.copytree(pending, repaired / pending.name)
state["scaler"]["scale"] = 1024.0
state["scaler"]["_growth_tracker"] = 0
# latest.pt wins a tie with best.pt if both are at the same safe boundary.
save(repaired / "latest.pt", state)
print("PREVIOUS_OUTPUT =", repr(str(repaired)))
del state
```

Đặt `PREVIOUS_OUTPUT` bằng đường dẫn vừa in, giữ FP16 và dùng working folder trống cho phiên nhập checkpoint. Chạy smoke rồi chạy giới hạn một phiên ngắn để đối chiếu log vượt qua update lỗi, sau đó lưu output phiên mới. Giữ lại bản checkpoint gốc và ghi đợt reset scale vào nhật ký thực nghiệm. Nếu lỗi lặp ngay khi scale thấp, hoặc forward loss là NaN/Inf, giữ checkpoint an toàn và điều tra nhóm dữ liệu hay toán tử gây lỗi trước khi tiếp tục.
