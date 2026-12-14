# Kết quả CampusFlow V2

Baseline khóa đạt **84,84% micro-F1 tại IoU 0,50**, với 944.254 TP, 135.630 FP và 201.704 FN trên 21.927 frame thuộc 11 clip. Lượt đọc lại dự đoán đã khớp tới từng lớp và clip. Manifest test, ROI và 11 tệp nhãn khớp checksum đã khóa. [Kết quả đọc lại](baseline_replay.json) · [Checksum](input_hash_verification.json)

| Thử nghiệm | Kết quả trên dev ngoài CampusFlow |
| --- | --- |
| Kiểm toán FN, sàn ứng viên 0,03 | R-LiViT có 1.309 hộp bị lọc, 966 lỗi định vị, 3.525 thiếu ứng viên đủ gần và 246 cạnh tranh ghép. BDD Dark lần lượt là 1.000, 715, 1.268 và 22. |
| Pha tọa độ toàn ảnh và crop | Cặp IoU 0,60 và trọng số 0,25 tăng 0,014 điểm phần trăm trên BDD Dark, giảm 0,009 điểm trên R-LiViT. |
| Làm mượt và khôi phục qua thời gian | Làm mượt cách một frame, trọng số 0,25, tăng 0,126 điểm trên HELMET và 0,029 điểm trên VnTraffic. Các cách chèn hộp đều giảm F1. Hai nguồn video dùng quy ước nhãn khác CampusFlow, cache thời gian chỉ có hộp sau gộp. |
| Xác nhận chéo để phục hồi | Cấu hình crop 0,20 và IoU 0,45 tăng 0,079 điểm trên BDD Dark, giảm 0,013 điểm trên R-LiViT. |
| Xác nhận chéo để lọc hộp | Giới hạn confidence toàn ảnh 0,15, crop từ 0,08 và IoU từ 0,50 giảm 62 FP và mất 19 TP trên BDD Dark, tăng 0,090 điểm. F1 R-LiViT tăng 0,002 điểm. |
| Học bộ lọc ngữ cảnh | Logistic tăng F1 lớp người 0,248–0,372 điểm ở ba nhóm R-LiViT và giảm 0,235 điểm trên BDD Dark. HistGradientBoosting tăng 0,114 điểm ở một nhóm R-LiViT, hòa ở hai nhóm và giảm 0,115 điểm trên BDD Dark. Mọi ngưỡng được chọn cho xe máy giữ nguyên hộp. [Kết quả giữ riêng từng nhóm](dev_context_holdouts.json) |

[Audit R-LiViT](dev_miss_audit.json) · [Pha tọa độ và audit BDD Dark](dev_geometry_scores.json) · [Thử theo thời gian](dev_temporal_scores.json) · [Phục hồi hộp](dev_cross_source_rescue.json) · [Lọc hộp](dev_cross_source_verify.json)

## Nhánh tile nhỏ

Lượt bổ sung trên đủ 467 frame 10 FPS dùng ứng viên lưu trước gộp. Khôi phục hộp thật tốt nhất trên HELMET thêm 3 TP và 14 FP, tăng 0,003 điểm phần trăm. Các biến thể khôi phục không tăng trên VnTraffic. Làm mượt tăng tối đa 0,216 điểm trên HELMET với cửa sổ ±2 frame và 0,026 điểm trên VnTraffic với cửa sổ ±1 frame. [Kết quả cache trước gộp](dev_temporal_premerge_scores.json)

Lọc trùng bằng hộp hỗ trợ ở hai phía giảm 157 FP và giữ TP trên VnTraffic khi cho phép xét hộp khác lớp, tăng 0,717 điểm. Khi yêu cầu cùng lớp dự đoán ở tất cả các frame, mức giảm còn 8 FP và mức tăng còn 0,036 điểm. Trên HELMET, quy tắc giảm 3 FP và mất 3 TP, khiến F1 giảm 0,106 điểm.

Trong các FN thiếu ứng viên ở sàn 0,03, đối tượng nhỏ chiếm phần lớn. R-LiViT có 1.539 người nhỏ và 104 xe máy nhỏ trong nhóm này. BDD Dark có 435 người nhỏ và 14 xe máy nhỏ. Hai tập cũng có nhiều ô tô nhỏ bị bỏ sót, lần lượt 1.451 và 519. Nhánh tile đầu tiên đo người và xe máy theo trọng tâm của CampusFlow. Số xe máy trên dev còn ít, nên điểm gộp tăng chưa đủ để kết luận riêng cho xe máy.

[Tiến độ tile](PROGRESS.md) · [Tiến độ bộ lọc học từ ngữ cảnh](CALIBRATION_PROGRESS.md)

Lượt tile nhỏ đủ 1.448 frame chạy thêm 413,7 giây, khoảng 3,50 frame/giây cho riêng lượt bổ sung gồm chấm và ghi cache. Ngưỡng 0,35 thêm 6 TP và 11 FP trên BDD Dark (+0,009 điểm F1), thêm 3 TP và 18 FP trên R-LiViT (−0,033 điểm). Ở sàn 0,08, kiểm toán ứng viên tìm đúng một người nhỏ có IoU từ 0,50 trong nhóm thiếu hộp cũ ở IoU 0,25, và không tìm được xe máy nhỏ nào trong nhóm đó. Lượt này dùng tile bám dải ngang tương đối và quy tắc gộp đơn giản. [Điểm theo tập và lớp](dev_small_tile_scores.json) · [Kiểm toán ứng viên mới](dev_small_tile_recall_audit.json)

Lượt tile tối đa 768×456 trên 467 frame 10 FPS chấm ba chế độ, gồm mọi frame, chỉ frame chẵn và frame chẵn có nội suy frame lẻ. Cấu hình tốt nhất trên HELMET là frame chẵn có nội suy ở ngưỡng 0,35, tăng 0,061 điểm, thêm 2 TP và 3 FP. Mọi cấu hình trên VnTraffic đều giảm F1 và không tăng TP. [So sánh chế độ tile 10 FPS](dev_tile_cadence_scores.json)

## Detector bổ sung

D-FINE được chấm lại trên 936 frame R-LiViT, với 30 cấu hình theo lớp mục tiêu, kích thước hộp và confidence. Cả ba lượt chọn ngưỡng trên các camera còn lại đều chọn baseline, đạt 63,399% micro-F1 gộp. [Kết quả giữ riêng camera](dev_dfine_holdouts.json)

YOLOE-26x bổ sung người và xe máy trên 1.448 frame dev. So với baseline, F1 gộp giữ riêng giảm **0,036 điểm phần trăm**. BDD Dark giảm 0,024 điểm, location_1 giảm 0,146 điểm và hai nhóm còn lại giữ baseline. Lượt bổ sung tốn 284,5 giây gồm chuẩn bị, suy luận, chấm và ghi kết quả. [Điểm từng ngưỡng](dev_yoloe_scores.json) · [Kết quả giữ riêng nhóm](dev_yoloe_holdouts.json)

## Ngưỡng xe buýt và xe tải

Cả bốn lượt chọn ngưỡng trên các nhóm dev còn lại đều chọn confidence chung 0,25 cho xe buýt và xe tải. F1 gộp trên nhóm giữ riêng tăng **0,164 điểm phần trăm**, giảm 152 FP và mất 26 TP. BDD Dark, location_1 và location_7 tăng, còn location_3 giảm 0,044 điểm. location_7 không có nhãn xe tải nên mức giảm FP ở nhóm đó chỉ phản ánh độ chính xác trên cảnh không có xe tải. Lượt replay CampusFlow trước đó của chính sách này tăng khoảng **0,067 điểm**, dưới mốc 0,30 điểm để thay cấu hình chính. [Kết quả dev theo nhóm và lớp](dev_vehicle_protection.json) · [Replay CampusFlow](../campusflow_next/source_transfer/complete_class_composition.json)

## V2.5 · Học khôi phục hộp YOLO26x

Trên 1.448 frame và bốn nhóm dev giữ riêng, micro-F1 gộp tại IoU 0,50 là **63,294%** cho baseline, **63,317%** với luật xác nhận chéo, **63,291%** với Logistic và **63,324%** với HistGradientBoosting. Bộ lọc V2 đạt **63,496%**. Ghép bộ lọc với Logistic đạt **63,493%** và với HistGradientBoosting đạt **63,526%**. HistGradientBoosting thêm 23 TP và 32 FP so với bộ lọc V2. Tổ hợp tăng điểm trên ba nhóm so với baseline và giảm 0,080 điểm ở location_3.

Xe máy chỉ có 10 trường hợp bỏ sót có thể khôi phục tại IoU 0,50 sau loại trùng, nên không đủ dữ liệu học qua các lượt giữ riêng. Đợt này dùng đặc trưng không gian từ cache dev. Các nguồn video liên tiếp hiện có dùng quy ước nhãn khác CampusFlow. Mức tăng riêng do bộ học là 0,030 điểm phần trăm so với bộ lọc V2 và chưa có bằng chứng đủ để chọn một cấu hình mới cho CampusFlow. [Kết quả học và đối chứng](dev_learned_recovery.json)

## Quyết định CampusFlow

Thêm khoảng cách chuẩn hóa tới mép crop trong V2.5 cho điểm gộp **63,503%** với HistGradientBoosting và **63,516%** với Logistic khi ghép cùng bộ lọc V2. Cả hai thấp hơn tổ hợp 63,526% của lượt không dùng đặc trưng mép. Kiểm tra theo nhóm vẫn cho mức tăng nhỏ và có nhóm giảm, nên V2.5 kết thúc ở dev. [Đối chứng đặc trưng mép crop](dev_learned_recovery_margin.json)

Đã kiểm chứng cấu hình V2 gồm xác nhận crop và ngưỡng xe buýt/xe tải trên đủ 21.927 frame thuộc 11 clip. F1 tăng từ 84,845% lên 84,969%, tức **+0,124 điểm phần trăm**. Khoảng tin cậy ghép cặp là +0,022 đến +0,258 điểm và tốc độ giảm từ 2,74 xuống 1,99 FPS. Giữ YOLO26x baseline làm cấu hình chính theo mốc thay thế 0,30 điểm của plan. [Báo cáo kiểm chứng CampusFlow](CAMPUSFLOW_RESULT.md)
