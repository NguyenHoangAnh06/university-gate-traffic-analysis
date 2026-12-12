# Báo cáo sự cố FP16 của SSD300 trên Kaggle

## Phát hiện

Theo log người dùng cung cấp, M02 SSD300-VGG16 trên Tesla T4, FP16, batch 1 và accumulation 4 đã dừng do `Nonfinite accumulated gradient before update 11232`. Recovery gần nhất ở epoch nội bộ 0, cursor 44.800/75.895, update 11.200, scale 32.768 và growth tracker 1.200. Sau khi đặt riêng scale về 1.024 và growth tracker về 0, M02 chạy thêm 100 updates. Loss tại update 11.225 là 3,74415 trước khi sửa và 3,74416 sau khi sửa. Lượt chạy lại vượt update lỗi 11.232.

**Lỗi điều khiển AMP đã xác nhận trong source v1.** `run()` unscale đúng tại biên accumulation nhưng dừng ngay khi norm không hữu hạn, trước khi `GradScaler.step()` có thể bỏ qua optimizer update và trước khi `GradScaler.update()` có thể backoff. Ở nhánh còn lại, v1 cũng dừng nếu scale giảm sau `step/update`. Hai nhánh đều ngăn việc phát lại nhóm accumulation đang lỗi. Scheduler của v1 chạy sau optimizer ở đường thành công. Quy tắc scale cố định trong cả effective batch phù hợp ví dụ AMP của PyTorch. [PyTorch AMP và accumulation](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)

**Giả thuyết được củng cố là gradient FP16 trong backward bị overflow do scale cao.** Việc giảm riêng scale giúp vượt lỗi trên cùng checkpoint và seed. Giá trị scale từ checkpoint tương thích với scale khởi tạo 1.024, growth factor 2, interval 2.000. Lỗi v1 không in gradient từng tensor hoặc scale tại update 11.232, nên chưa xác định được toán tử đầu tiên sinh Inf/NaN hay gradient FP16 nào bị tràn. Lượt phục hồi là số liệu do người dùng cung cấp.

| Dấu hiệu | Diễn giải và xử lý v2 |
|---|---|
| Loss forward là NaN/Inf | Dừng ngay tại microbatch và ghi nguyên nhân. Backoff chỉ tác động vào backward. |
| Loss hữu hạn, gradient có phần tử NaN/Inf khi bật GradScaler | Thử lại cùng nhóm ở scale nhỏ hơn. Thành công tại scale thấp hơn cho thấy lỗi nhạy với scale. |
| Gradient NaN/Inf còn tồn tại sau backoff hoặc xảy ra khi tắt scaler | Dừng và lưu chẩn đoán. Cần xem xét bất ổn thật của gradient hoặc toán tử. |
| Norm NaN/Inf nhưng mọi phần tử gradient hữu hạn | Ghi lỗi riêng và dừng. Norm hiện cộng bằng FP64 cho gradient FP32, nên tràn của phép tính norm là khả năng thấp trong pipeline này. |
| Norm lớn nhưng hữu hạn | Ghi norm và giữ quy tắc optimizer hiện tại. Không đặt ngưỡng clipping dựa vào sự cố này. |

## Thay đổi v2

- Trainer giữ đúng các microbatch CPU của một nhóm. Với FP16, chụp Python/NumPy/Torch CPU và CUDA RNG của thiết bị đang dùng cùng các model buffer, gồm BatchNorm running statistics. Phát lại dữ liệu và các thao tác ngẫu nhiên từ đầu nhóm.
- Khi phát hiện tensor gradient không hữu hạn, không gọi optimizer step; giảm scale bằng backoff factor hiện hành qua `GradScaler.update(new_scale=...)` và reset growth tracker như một lần backoff. Sau đó xóa gradient và phục hồi RNG/buffer. Đường thành công giữ `unscale → step → update`. Scheduler, cursor, global update và loss chỉ commit khi optimizer thực sự bước.
- Có tối đa **5 lần retry** sau lần đầu. Với backoff 0,5, nhóm lỗi ở 32.768 có thể được thử lại đến 1.024. Nếu vẫn lỗi, v2 dừng, ghi chẩn đoán và, với FP16 đã rollback, lưu `latest.pt` tại cursor an toàn với scale mới. Khi scaler tắt và có lỗi, các checkpoint đã lưu trước đó là mốc an toàn.
- Log mỗi overflow/retry/recovery/stop với epoch, cursor đầu và cuối nhóm, update đã commit, update đang thử, LR, image ID theo microbatch, norm khi có, scale trước/sau và nguyên nhân. Báo cáo run và checkpoint lưu bộ đếm, giữ đồng bộ khi resume. Với M01, reader patch đưa thêm ID ảnh nguồn phục vụ log.
- Giữ growth/backoff mặc định và init scale 1.024. Một scale cap sẽ thay đổi lịch scale của cả các nhóm hữu hạn và chưa có dữ liệu đủ để chọn ngưỡng theo kiến trúc. v2 dùng retry giới hạn làm thay đổi duy nhất trong xử lý overflow. Không tự fallback precision ở notebook v2.

M01, M04 và M05 dùng cùng trainer nên từng model có thể gặp loại lỗi này khi chạy FP16. Điều kiện tràn phụ thuộc activation, toán tử backward, nhóm ảnh và GPU. Kiểm thử hiện tại tái hiện bằng toán tử tuyến tính FP16, không xác nhận rằng các model còn lại sẽ tràn tại cùng scale hoặc update. P04, IG03, mapping, sampler, evaluator, LR, SGD, scheduler, batch, accumulation và số epoch giữ cấu hình trước đó.

## Kiểm thử và bàn giao

| Kiểm thử | Kết quả |
|---|---|
| PyTorch CPU autocast FP16 và GradScaler thật, scale 32.768 → 16.384 → 8.192 | PASS · Weight/optimizer không đổi trước khi retry thành công; kết quả khớp chế độ scale thấp |
| Replay chính xác thứ tự batch, Python/NumPy/Torch RNG và buffer | PASS |
| Loss forward NaN, gradient NaN kéo dài, norm lỗi với gradient hữu hạn, BF16 không retry | PASS |
| Resume sau overflow, checkpoint dừng an toàn, cursor, scheduler, optimizer, loss và nhóm cuối ngắn | PASS |
| Đường gradient hữu hạn khớp đường AMP cũ, regression IG03/P05/M03 | PASS · 31 tests passed, 1 CUDA test skipped |
| CPU smoke qua trainer v2 cho M01, M02, M04 và M05 với ảnh Validation thật | PASS · FP32, weights khởi tạo ngẫu nhiên, một update cho mỗi model |
| Source archive v2, import và 5 test AMP trực tiếp từ ZIP giải nén, ba notebook | PASS |
| CUDA probe thực trên Kaggle và kiểm ổn định dài hạn của model | Chưa chạy |

- `D:/kaggle-baseline-staging/detection-training-amp-recovery.zip` có 486.768.457 byte, SHA-256 `154a19cbabce95cc4e128b4eb3dc43384846a3f9d00c4bdd8eb76d217ea9be43`. Bản mới giữ pretrained weights, config và các module dữ liệu đã đóng gói từ v1.
- `D:/kaggle-baseline-staging/detection-training.zip` của M02 có SHA-256 `404b96457ff3e7f9c6e68ea561dad14c5f186dbddf6069493fd6c8b8a108c22d` trước và sau khi đóng gói. Notebook M02 không được cập nhật trong đợt này. Checkpoint v1 tiếp tục dùng source v1 theo identity đã khóa. Bản v2 dành cho các lượt mới.
- Source thay đổi ở `kaggle_baselines/{amp_recovery,train,windows}.py`. Thêm `tests/test_amp_recovery.py` và `kaggle_baselines/tools/package_amp_source.py`. Cập nhật M01, M04, M05 và staged vào `D:/kaggle-baseline-staging/notebooks-amp-recovery/`.
- Không thao tác lên phiên M02 trên Kaggle. Lượt RetinaNet local vẫn chạy trong lúc kiểm thử CPU.

[Hướng dẫn tách source v1/v2, CUDA probe và khôi phục M02](KAGGLE_AMP_RECOVERY_GUIDE.md)
