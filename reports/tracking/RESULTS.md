# Ket qua tracking CampusFlow

21.927 frame, 11 video, 10 FPS, 5 lop. Doi chieu voi pseudo-ID reviewed25.

| Tracker | IDF1 | HOTA macro | AssA macro | IDSW |
|---|---:|---:|---:|---:|
| botsort | 64.61% | 61.40% | 67.20% | 128071 |
| botsort60 | 64.35% | 61.39% | 67.20% | 127997 |
| bytetrack_motion | 62.56% | 60.23% | 64.71% | 139191 |
| bytetrack | 62.50% | 60.14% | 64.54% | 139214 |
| iou | 62.05% | 59.38% | 63.44% | 47642 |
| ocsort | 60.03% | 59.69% | 63.95% | 156423 |

BoT-SORT mac dinh la cau hinh CampusFlow de xuat cho IDF1 tong the. Buffer 60 giu ID qua 135/1835 gap dai 31-60 frame, so voi 46/1835 cua mac dinh.

ByteTrack mac dinh duoc chon tren Yangon. Noi offline tren CampusFlow tang 0.055 diem IDF1. Khoang bootstrap 95% tu -0.055 den +0.179 diem.

Da doi chieu 66/66 dau ra voi detector. Can ID Gold de xac nhan do chinh xac tuyet doi. Chua co GT dem luu luong.

[Chi tiet](FINAL_COMPARISON.json) | [Kiem tra](REPLAY_AUDIT.json) | [Gap](baselines/gap_recovery.csv)


## Kiểm tra khả năng chuyển sang dữ liệu ngoài

Trên Yangon, đã quét 24 cấu hình cho mỗi họ ByteTrack và BoT-SORT. Cấu hình mặc định được giữ sau vòng phát triển. Trên clip giữ riêng, ByteTrack đạt 27,76% IDF1 và BoT-SORT đạt 24,48%. HSV và embedding ResNet18 không cải thiện cấu hình được chọn khi thử nối các track xe máy.

[ByteTrack](yangon_lifecycle_sweep.json) · [BoT-SORT](yangon_botsort_sweep.json) · [ResNet18](yangon_embedding_pilot.json)

## Tốc độ

Bảng runtime dùng thời gian đo khi replay cache trên cả 11 clip. Số đo gồm ghép ID và tạo đầu ra trong bộ nhớ. Tải CPU thay đổi giữa các lượt. Tốc độ detector và tốc độ đầu-cuối cần phép đo riêng.

[Thời gian và FPS từng clip](runtime.json)

Chạy lại BoT-SORT trên CPU khớp từng box và ID đã lưu ở cả 21.927 frame. Lấy tổng thời gian cập nhật năm lớp cho mỗi frame và bỏ 10 frame đầu mỗi clip, độ trễ gộp là **9,13 ms p50** và **24,81 ms p95**. HUST_001 có p95 cao nhất, **35,90 ms**. Replay cả bộ mất **250,67 giây** (87,47 FPS), cộng **5,25 giây** đọc và phân nhóm JSONL. Bộ nhớ vật lý đỉnh của tiến trình trên Windows là **586,75 MiB**, gồm thư viện, dữ liệu cache và bước đối chiếu. Phép đo này chỉ dùng box đã cache.

[Dữ liệu timing từng clip](profile_botsort.json)

## Kiểm tra quy tắc xuất track

| Tracker | IDF1 gốc | Chờ 5 quan sát | Lọc riêng track có ID dài 1–5 frame |
|---|---:|---:|---:|
| BoT-SORT | 64,61% | 69,58% | 64,60% |
| ByteTrack | 62,50% | 67,66% | 62,53% |

Chờ 5 quan sát làm mất 176.233 box từng khớp tham chiếu ở BoT-SORT và 187.425 ở ByteTrack. Lọc riêng track 1–5 frame làm mất tương ứng 10.499 và 12.539 box từng khớp. Hai quy tắc chưa được đưa vào cấu hình chính.

[Ngưỡng xác nhận](campusflow_confirmation.json) · [Lọc track ngắn](campusflow_short_filter.json) · [Ảnh mẫu](SHORT_TRACK_VISUAL_AUDIT.md)

Trên đủ 11 clip, HOTA dùng cùng quy tắc xử lý nhãn thiếu ID như bảng tracking. Detection F1 dùng đầy đủ box tham chiếu, ghép theo confidence tại IoU 0,50. Dòng giữ hết khớp chính xác TP/FP/FN của detector đã chốt.

| Đầu ra BoT-SORT | IDF1 | HOTA | DetA | AssA | LocA | Detection F1 | Detection recall | Box xuất |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Giữ hết | 64,61% | 61,40% | 59,27% | 67,20% | 89,66% | 85,07% | 82,10% | 1.066.019 |
| Xuất từ quan sát thứ năm | 69,58% | 60,13% | 56,43% | 66,77% | 90,14% | 69,43% | 54,11% | 640.375 |
| Bỏ track được gán ID dài 1–5 frame | 64,60% | 61,58% | 59,33% | 67,41% | 89,68% | 84,44% | 80,93% | 1.050.690 |

Giữ đầu ra đầy đủ. Chờ năm quan sát làm giảm HOTA 1,27 điểm và detection F1 15,64 điểm. Lọc track ngắn tăng HOTA 0,18 điểm, giảm detection F1 0,63 điểm và gần như không đổi IDF1.

[HOTA và các thành phần](filter_hota.json) · [Detection theo lớp](filter_detection.json)

## Nối lại sau mất dấu

Hai cấu hình BoT-SORT dùng cùng box. Một cơ hội được tính khi hai đầu khoảng mất dấu ghép được với cùng pseudo-ID ở IoU 0,50. Bảng gộp đủ 11 clip.

| Số frame mất | Cơ hội | Buffer 30 giữ ID | Buffer 60 giữ ID |
|---|---:|---:|---:|
| 1–5 | 31.140 | 12.990 | 12.962 |
| 6–10 | 4.934 | 1.157 | 1.213 |
| 11–30 | 5.187 | 737 | 768 |
| 31–60 | 1.835 | 46 | 135 |
| Trên 60 | 260 | 4 | 8 |

Trong nhóm 31–60 frame, buffer 60 giữ thêm 89 ID, gồm 67 người, 19 xe máy và 3 ô tô. Nhóm này thiếu cơ hội có đủ hai đầu với xe buýt và xe tải. Các khoảng mất dấu gộp cả che khuất, thiếu detection và ra ROI. Hai video đối chiếu hiển thị cùng frame, cùng box, với màu và số ID theo từng tracker.

[Bảng phục hồi theo lớp](baselines/gap_recovery_by_class.csv) · [HUST_002, frame 0–99](hust_002_buffer_comparison.mp4) · [NEU_001, frame 0–99](neu_001_buffer_comparison.mp4)

Trong 1.835 khoảng dài 31–60 frame, 1.279 khoảng thiếu pseudo-ID đó suốt phần giữa, 553 khoảng có nhãn cùng ID ở một phần, và 3 khoảng có nhãn cùng ID ở mọi frame giữa nhưng box detector không ghép được theo giao thức benchmark. Trong 89 lần giữ ID tăng thêm nhờ buffer 60, 64 lần thuộc nhóm thiếu nhãn ở giữa và 25 lần thuộc nhóm có nhãn một phần. Cả hai buffer đều không giữ được ID ở ba khoảng có nhãn liên tục. Thiếu nhãn cùng ID có thể liên quan tới che khuất, ra ROI hoặc nhãn tham chiếu, cần duyệt ảnh để phân biệt.

[Độ phủ pseudo-ID bên trong khoảng mất dấu](gap_reference_support.csv)

Đối chiếu box IoU từng frame trong ba khoảng có pseudo-ID liên tục cho thấy 50/113 frame có box lớp khác tại IoU ≥ 0,50. HUST_002 có 36 frame nhãn ô tô chồng với dự đoán xe buýt. VUTM_001 có 14 frame nhãn ô tô chồng với dự đoán xe tải. Trong 63 frame còn lại, không có box cùng lớp đạt IoU 0,10. Các cặp khác lớp cần soát ảnh để xác định nhãn hay detector sai. Không có frame nào trong mẫu này có ứng viên cùng lớp đạt IoU 0,50.

[Chẩn đoán IoU của 113 frame](continuous_reference_gap_diagnosis.csv)

Soát ảnh đầu, giữa và cuối đoạn chồng khớp của từng xe. HUST_002 là xe van chở khách màu đen, còn VUTM_001 là xe van màu bạc có hàng cửa kính bên thân. Sáu ảnh mẫu đều cho thấy hai box đang chỉ cùng một xe. Dự đoán truck ở VUTM_001 có dấu hiệu sai lớp. Với HUST_002, lựa chọn car hay bus phụ thuộc quy ước cho xe van chở khách. Plan gán nhãn đánh dấu xe van và xe khách nhỏ là các trường hợp cần thống nhất. Audit giữ nguyên nhãn đã khóa.

[Ảnh gốc kèm box tham chiếu xanh và box detector cam](continuous_gap_vehicle_review.jpg)

ByteTrack nối offline có 588 lần nối. Có 285 lần khớp cùng pseudo-ID ở hai đầu, 115 lần khác ID và 188 lần thiếu căn cứ. Cải thiện IDF1 gộp là 0,055 điểm phần trăm.

Áp dụng cùng cấu hình nối offline đã khóa từ VnTraffic cho BoT-SORT buffer 30, chỉ trên bốn lớp phương tiện, với gap tối đa 10 frame và IoU 0,50. Phép thử có 426 lần nối và giữ nguyên box, lớp, confidence tại cả 21.927 frame. IDF1 giảm từ 64,61% xuống 64,52% (−0,091 điểm phần trăm, khoảng bootstrap 95% từ −0,211 đến +0,031). HOTA giảm từ 61,40% xuống 61,38%. Giữ BoT-SORT tuần tự cho cấu hình chính.

[Đối chứng BoT-SORT với nối offline](offline_botsort/COMPARISON.json)

Ghép box tại đúng hai đầu của 426 lần nối cho 162 cặp cùng pseudo-ID, 107 cặp khác và 157 cặp thiếu ít nhất một đầu có pseudo-ID. Trong 269 cặp chấm được, 60,22% cùng pseudo-ID. Cả 107 cặp khác ID đều là xe máy. Kết quả này đo mức đồng thuận với nhãn tham chiếu. Chưa có Gold để xác minh từng ca.

[Audit hai đầu từng lần nối BoT-SORT](offline_botsort/offline_merge_audit.csv)

[Chi tiết từng cặp](offline_merge_audit.csv)
[Bảng theo lớp](metrics_by_class.csv) · [Bảng theo video](metrics_by_clip.csv) · [IDF1 ngày/đêm](LIGHTING_IDENTITY.json)
[Bảng HOTA cuối theo ngày và đêm](FINAL_COMPARISON.json) đã tính lại với ánh xạ dark → night và kiểm tra đối chiếu độc lập IDF1.
[IDF1, số quan sát có ID và IDSW theo lớp/ngày đêm](lighting_metrics_by_class.csv).

## Đổi ID và số quỹ đạo tham chiếu

| Lớp | Quỹ đạo ngày | Quỹ đạo đêm | IDSW/1.000 quan sát ngày | IDSW/1.000 quan sát đêm |
|---|---:|---:|---:|---:|
| Người | 10.287 | 3.647 | 193,4 | 170,5 |
| Xe máy | 7.105 | 3.172 | 119,0 | 137,9 |
| Ô tô | 534 | 110 | 23,4 | 19,0 |
| Xe buýt | 13 | 7 | 34,3 | 19,3 |
| Xe tải | 20 | 2 | 17,0 | 5,0 |

Bảng dùng BoT-SORT buffer 30. Quỹ đạo là pseudo-ID riêng theo clip và lớp. Xe tải ban đêm chỉ có hai quỹ đạo và 202 quan sát, với 10 box khớp cùng lớp ở IoU 0,50. Mức 5,0 IDSW/1.000 ứng với một lần đổi ID. Cần đọc cùng độ phủ detection và IDF1 vì đối tượng mất box không tạo thêm lần đổi ID tại những frame bị bỏ sót.

[Số quỹ đạo, số quan sát và đổi ID của sáu cấu hình](tracking_support_by_class.csv)

Trong audit hai quan sát ghép với cùng pseudo-ID, BoT-SORT buffer 30 có **4.881** lần đổi giữa hai ID đã gán khi hai frame liền nhau và **5.608** lần sau khoảng trống. Buffer 60 có tương ứng **5.521** và **5.890**. Với buffer 30, thêm **75.852** cặp có cả hai box chưa được gán ID. Chúng xuất hiện trong danh sách mã ID thay đổi do mỗi box chưa gán mang một mã âm riêng. Audit này dùng quy tắc ghép hai quan sát trong `failure_events.csv`; chỉ số IDSW chuẩn của TrackEval vẫn được báo riêng.

[Chuyển trạng thái gán ID theo tracker, clip và lớp](id_transition_types.csv)

Audit đổi chéo đếm một cặp khi hai pseudo-ID khác nhau cùng đổi từ A sang B và từ B sang A ở hai frame liền nhau. BoT-SORT buffer 30 có 15 cặp (14 người, 1 xe máy), buffer 60 có 12, ByteTrack 20, OC-SORT 28, và IoU + Hungarian + vận tốc 40. Ở NEU_001 frame 545, cả hai buffer BoT-SORT và OC-SORT cùng xuất hiện tín hiệu đổi chéo trên một cặp người. Cần duyệt hình ảnh độc lập để phân biệt lỗi của tracker với cách ghép box hoặc lỗi pseudo-ID. Phép đếm chỉ bao phủ cặp đổi chéo đồng thời có ID ở cả hai đầu.

[Danh sách cặp](reciprocal_id_swaps.csv) · [NEU_001, video đối chiếu frame 525–565](neu_001_swap_frame545.mp4)
[Cấu hình BoT-SORT đã khóa và phiên bản thư viện](SELECTED_TRACKER_CONFIG.json).
TrackTrack trên đủ 11 clip đạt 43.27% IDF1, 53.65% HOTA và 60.1 FPS tracking từ cache. [Bảng điểm](tracktrack_optional/common_metrics.json) · [Kiểm tra 21.927 frame](tracktrack_replay_audit.json).
[Thử nghiệm chung ID ô tô và xe tải, giữ nguyên box và lớp detector](shared_car_truck.json).

Mở rộng phương án ghép chung sang ô tô, xe buýt và xe tải trong một tracker trên 11 clip, giữ lớp box khi chấm. IDF1 ô tô thay đổi 80,19% → 80,23%, xe buýt 78,19% → 78,10%, xe tải 37,86% → 36,52%. IDF1 gộp năm lớp vẫn là 64,61% sau làm tròn. Giữ phương án ghép riêng theo lớp. Đây là đối chứng thăm dò trên pseudo-ID, xuất phát từ ca xe van bị đứt track khi lớp dự đoán thay đổi.

[Kết quả theo lớp và clip](shared_vehicle_tracking.json)
[Bảng theo trường](metrics_by_site.csv) · [Bảng theo ngày và đêm](metrics_by_lighting.csv). Các bảng bổ sung LocA, MOTA và IDF1 macro.

### Độ nhạy thứ hạng IDF1 theo clip và trường

Gộp lại IDTP, IDFP và IDFN sau khi bỏ từng clip hoặc từng trường, với sáu cấu hình trong bảng chính. BoT-SORT buffer 30 đứng đầu cả 11 lượt bỏ một clip, hơn buffer 60 từ 0,20 đến 0,31 điểm phần trăm. Khi bỏ toàn bộ ba clip HUCE, IoU + Hungarian + vận tốc đứng đầu với 68,60%, so với 68,50% của BoT-SORT. Khi bỏ từng trường còn lại, BoT-SORT vẫn đứng đầu. Riêng tại HUCE, BoT-SORT đạt 52,59% và IoU + Hungarian + vận tốc đạt 41,84%. Các phép tính dùng cùng pseudo-ID và mô tả độ nhạy của thứ hạng trên bộ test hiện có.

[Thứ hạng và số đếm cho từng lần bỏ nhóm](id_rank_sensitivity.csv)

### Đối chứng ngoài trên VisDrone2019-MOT

Năm tracker nhận cùng cache YOLO26m COCO 960 trên năm chuỗi sàng lọc. Hai tracker dẫn đầu được replay trên hai chuỗi xác nhận đã khóa trước. IoU + Hungarian + vận tốc đạt 38,03% IDF1 và 26,53% HOTA trên sàng lọc, rồi 57,27% và 29,36% trên xác nhận. BoT-SORT buffer 30 đạt tương ứng 31,84% và 24,02%, rồi 47,42% và 25,63%. Thí nghiệm dùng video drone, thứ tự frame gốc, ID tham chiếu có sẵn và quy tắc ignore riêng. Chưa xác minh timestamp thật để quy đổi buffer sang giây. Kết quả xác nhận thứ hạng phụ thuộc miền dữ liệu và cấu hình detection chung.

[Sàng lọc](visdrone_mot_benchmark/screen_summary.json) · [Xác nhận](visdrone_mot_benchmark/confirm_summary.json)

Trên hai chuỗi xác nhận, hai tracker có cùng 16.228 box khớp theo CLEAR ở IoU 0,50. IoU + Hungarian có thêm 2.282 quan sát khớp danh tính (IDTP), trong đó 2.117 đến từ người và ô tô. IDF1 của hai lớp này lần lượt là 50,13% và 76,20%, so với 38,80% và 66,31% của BoT-SORT. Xe buýt và xe tải chỉ có 264 và 77 quan sát tham chiếu. Bảng theo chuỗi để trống metric cần nhãn tham chiếu khi lớp không có support.

[Kết quả theo lớp và chuỗi](visdrone_mot_benchmark/by_sequence_class.csv)

Thăm dò cổng IoU 0,10/0,30/0,50 cho baseline vận tốc trên năm chuỗi sàng lọc VisDrone. Cổng 0,10 đạt IDF1 38,98% và HOTA 26,19%, so với 38,03% và 26,53% của mặc định 0,30. Cổng 0,10 qua điều kiện chọn cấu hình đã đặt trước lượt mới (IDF1 tăng ít nhất 0,50 điểm, HOTA giảm tối đa 0,50 điểm). Trên hai chuỗi xác nhận, IDF1 tăng từ 57,27% lên 58,77% và HOTA từ 29,36% lên 29,99%. Hai chuỗi xác nhận đã được dùng trong benchmark baseline trước đó, nên đây là thăm dò thêm trên VisDrone.

[Kết quả ngưỡng ghép](visdrone_mot_gate_sweep.json)

Chuyển cổng 0,10 đã chọn từ VisDrone sang 11 clip CampusFlow với cùng cache detector. So với cổng 0,30, IDF1 tăng 62,05% → 62,41%, HOTA tăng 59,38% → 59,91% và IDSW giảm 47.642 → 46.686. IDF1 tăng ở 8/11 clip. Khoảng bootstrap 95% của mức tăng IDF1 là −0,04 đến +0,86 điểm phần trăm. BoT-SORT vẫn dẫn trước về IDF1 (64,61%) và HOTA (61,40%). Điểm CampusFlow dựa trên pseudo-ID.

[Kết quả chuyển cổng IoU sang CampusFlow](visdrone_iou_transfer/RESULTS.json)

BoT-SORT giữ cặp ngưỡng high/new 0,25/0,25 sau thăm dò trên năm chuỗi VisDrone. Cặp mặc định đạt 31,84% IDF1, 24,02% HOTA và 9.501 IDSW. Ba cặp hạ ngưỡng đạt 30,64–30,81% IDF1 và 10.872–10.989 IDSW. Cặp mặc định chạy lại trên hai chuỗi xác nhận khớp kết quả 47,42% IDF1 trước đó.

[Kết quả cặp ngưỡng confidence](visdrone_botsort_confidence.json)

Giữ cổng IoU 0,10, đối chứng dự đoán vận tốc với giữ vị trí box cuối. Trên hai chuỗi xác nhận VisDrone, dự đoán vận tốc đạt 58,77% IDF1 và 29,99% HOTA, so với 55,69% và 28,98%. Trên năm chuỗi sàng lọc, giữ vị trí cuối tăng IDF1 0,19 điểm nhưng giảm HOTA 0,67 điểm. [Kết quả](visdrone_velocity_ablation.json)
