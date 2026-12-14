# KẾ HOẠCH XÂY DỰNG GROUND TRUTH CHO 13 VIDEO GIAO THÔNG TỰ QUAY

> **Tên dự án:** Ground Truth Annotation Pipeline for Multi-Class Traffic Detection, Tracking & Flow Analysis  
> **Phiên bản:** v1.0 — 12/11/2026  
> **Mục tiêu:** Từ video gốc chưa gán nhãn → pseudo-label tự động → kiểm tra, sửa nhãn → **Ground Truth (GT) đủ tin cậy để đánh giá** các mô hình được huấn luyện trên dữ liệu công khai.  
> **Pipeline đề xuất:** YOLO → BoT-SORT / ByteTrack → SAM 2.1 → kiểm tra nhất quán thời gian → VLM hỗ trợ → CVAT + human verification → COCO/MOT + ground truth sự kiện đếm.

---

## 0. Kết luận và nguyên tắc bắt buộc

### 0.1. Phân biệt rõ TRAIN và TEST

| Nhóm | Dữ liệu | Vai trò |
|---|---|---|
| **Train / Validation để phát triển mô hình** | BDD100K, VisDrone2019, VnTraffic và các dữ liệu công khai phù hợp; MOT17/20 chủ yếu bổ trợ tracking người đi bộ | Huấn luyện, fine-tune, chọn mô hình, chọn ngưỡng |
| **Test ngoài miền (external test)** | **13 video tự quay** tại HUST, NEU, HUCE, VUTM, PTIT | Đánh giá khả năng tổng quát hóa trong môi trường giao thông Việt Nam |
| **Annotation models** | YOLO pretrained, BoT-SORT/ByteTrack, SAM2, VLM | **Chỉ hỗ trợ xây dựng GT**, không phải mô hình đang được chấm điểm |

**Không dùng bất kỳ frame, mask, box, track, GT hoặc thống kê nhãn của 13 video test để train/fine-tune, chọn checkpoint, hay tinh chỉnh ngưỡng cho mô hình nghiên cứu.** Nếu phát hiện lỗi GT sau khi chấm, được sửa theo quy trình kiểm duyệt, gắn phiên bản mới và chấm lại tất cả mô hình dưới cùng phiên bản GT.

### 0.2. Pseudo-label KHÔNG phải Ground Truth

- Confidence YOLO cao **không** đồng nghĩa nhãn đúng, và confidence thấp **không** đồng nghĩa đối tượng không tồn tại.
- SAM2 là mô hình **segment/propagate theo prompt**; không tự xác nhận class và không bảo đảm ID nhất quán trong cảnh đông, che khuất.
- Tracker có thể tạo **ID Switch**, **fragmentation**, gộp hai đối tượng hoặc tách một đối tượng thành hai track.
- LLM thuần text không thể nhìn video. Khi hỗ trợ kiểm tra hình ảnh, dùng **VLM** có đầu vào ảnh / chuỗi frame; kết luận VLM chỉ là đề xuất cho người duyệt.
- Tập GT phải được kiểm tra cả **false positive lẫn false negative**, đặc biệt những frame không có detection: chỉ review các box YOLO đã tìm thấy sẽ bỏ sót xe nhỏ.

**Nguyên tắc:** *Độ đúng của test set quan trọng hơn tốc độ gán nhãn.* Không tự động xóa prediction khó chỉ để dataset trông “sạch”.

---

## 1. Khảo sát bộ video thực tế

### 1.1. Nguồn dữ liệu

- Folder Google Drive: [Data / Video di quay](https://drive.google.com/drive/folders/1XBNgTP1eXNAJgbQr2G90Ha0AgoOj096w)
- Tổng cộng **13 video**, **5 địa điểm**, dung lượng khoảng **2,99 GB (thập phân)**.
- Dữ liệu gốc gồm `.MOV` và `.mp4`.
- **Chỉ mới xác nhận danh sách file, định dạng và dung lượng từ Drive; chưa khảo sát đầy đủ nội dung hình ảnh, FPS, độ dài, độ ổn định camera của cả 13 video.** Mọi quyết định về độ khó phải dựa trên khảo sát frame sau khi tải về.

| Site ID | Địa điểm | Số video | Dung lượng xấp xỉ | Các file |
|---|---|---:|---:|---|
| `hust` | Bách khoa Hà Nội | 3 | 733,7 MB | `IMG_8830.MOV`, `IMG_8821.MOV`, `IMG_8824.MOV` |
| `neu` | Kinh tế Quốc dân | 3 | 732,1 MB | `IMG_8831.MOV`, `IMG_8828.MOV`, `IMG_8827.MOV` |
| `huce` | Xây dựng | 3 | 746,3 MB | `IMG_8832.MOV`, `IMG_8829.MOV`, `IMG_8825.MOV` |
| `vutm` | VUTM (tên folder gốc) | 2 | 697,0 MB | `IMG_8486.MOV`, `IMG_8487.MOV` |
| `ptit` | Bưu chính Viễn thông | 2 | 77,5 MB | `1794469816924_8152258493545785954_8152258493545785954.mp4`, `1794469816925_8152258493545785954_8152258493545785954.mp4` |

> Lưu ý: Không suy ra FPS, thời lượng hoặc độ phân giải chung cho toàn bộ video dựa trên một file. Đặc biệt kiểm tra **rotation/orientation**, video iPhone dạng `.MOV`, codec HEVC/H.265, HDR, và **variable frame rate (VFR)**.

### 1.2. Inventory bắt buộc trước khi chạy model

Với **mỗi video**, ghi vào `manifest.csv`:

```text
video_id,site_id,source_filename,source_sha256,source_size_bytes,
width,height,codec,pixel_format,rotation,fps_nominal,fps_avg,
duration_sec,frame_count,vfr_flag,has_audio,
camera_motion,lighting,crowd_level,weather,remarks
```

- `video_id`: ví dụ `hust_001`, `neu_002`, `ptit_002`.
- `source_sha256`: khóa kiểm tra video gốc không bị sửa; số frame và thời gian phải truy ngược được về nguồn.
- `camera_motion`: `fixed / slight_shake / moving / unknown` (đánh giá bằng xem video, không đoán).
- `crowd_level`: `low / medium / high` (gán theo quy tắc có ghi lại, không dùng làm GT detection).
- `lighting`: `day / dusk / night / mixed`; thêm `glare / backlight / motion_blur` nếu thấy.
- Lưu thêm file ánh xạ **frame_index ↔ source_pts_ms ↔ canonical_frame_index**; đặc biệt cần cho VFR.

**Ví dụ khảo sát metadata** (đường dẫn được thay bằng file thực tế):

```bash
ffprobe -v error \
  -show_entries format=duration,size:stream=index,codec_name,width,height,avg_frame_rate,r_frame_rate,nb_frames,pix_fmt:stream_tags=rotate:stream_side_data=rotation \
  -of json "video.MOV"
sha256sum "video.MOV"
```

**Không ghi đè video gốc.** Nếu phải chuyển codec/rotation để dùng CVAT hoặc SAM2, tạo bản `canonical` và lưu lệnh chuyển đổi + hash.

### 1.3. Khảo sát hình ảnh ban đầu

Cho mỗi video, tạo **contact sheet** gồm 10–20 frame chia đều toàn thời lượng và một đoạn preview 10–20 giây. Kiểm tra:

- Góc nhìn và vị trí camera (cố định hay cầm tay), rung, zoom, thay đổi hướng quay.
- Các lớp thật sự xuất hiện; tỷ lệ xe máy so với ô tô; có người đi bộ hay không.
- Vật thể nhỏ, xa; che khuất; xe xếp hàng; nhiều đối tượng cắt ngang nhau.
- Tình trạng video: blur, chói, mưa, tối, xe bị cắt sát mép ảnh.
- Các **trường hợp không thuộc taxonomy 5 lớp**: xe đạp, xe đạp điện khó phân định, người ngồi trên xe máy, vật trang trí hình người, phương tiện chỉ thoáng qua.

**Deliverable:** `reports/dataset_audit.md`, `reports/contact_sheets/`, `manifest.csv`. Đây là chốt kỹ thuật trước khi cố định FPS và checkpoint annotation.

---

## 2. Quy định nhãn (Annotation Policy / Labeling Guideline)

### 2.1. Taxonomy chính thức: đúng 5 lớp

| Class ID | Tên nhãn | Quy tắc |
|---:|---|---|
| 0 | `pedestrian` | Người đang **đi bộ / đứng / di chuyển bằng chân** trong vùng quan sát; **không** gán người đang ngồi trên xe là pedestrian độc lập |
| 1 | `motorcycle` | Xe máy, xe tay ga, xe mô tô theo chính sách dự án; phân biệt với bicycle theo quan sát |
| 2 | `car` | Ô tô con, taxi, SUV, MPV không thuộc bus/truck |
| 3 | `bus` | Xe buýt/xe chở khách cỡ lớn theo hình dáng và công năng nhận diện được |
| 4 | `truck` | Xe tải và phương tiện chở hàng nhận diện được là truck |

**Cần chốt một lần trước khi gán hàng loạt:** xe bán tải, xe van, xe đạp điện, xe máy điện, xe cứu thương, xe khách và người dắt xe máy. Nếu khó phân loại nhất quán, tạo bảng quyết định kèm ảnh ví dụ. Tuyệt đối **không** ép đối tượng ngoài 5 lớp vào lớp gần giống cho đủ nhãn.

### 2.2. Các quy tắc đặc biệt

1. **Người lái/ngồi trên xe máy:** gán `motorcycle` cho phương tiện; không tạo thêm `pedestrian` cho người đang điều khiển/ngồi trên xe. Người xuống xe và đi bộ được gán `pedestrian` theo thời gian xuất hiện trên chân.
2. **Xe đạp / đối tượng ngoài 5 lớp:** lưu `out_of_scope` trong bảng kiểm duyệt, không map tùy tiện sang `motorcycle`. Nếu đối tượng đó có thể gây FP hoặc chồng lên đối tượng đánh giá, đánh dấu `ignore_region` theo chính sách metric đã công bố.
3. **Đối tượng nhỏ:** không đặt một ngưỡng pixel cố định trước khi xem video. Sau pilot, quy định `min_size` dựa trên khả năng người duyệt phân biệt được class và vẽ box; đối tượng không xác định được class phải vào hàng đợi `uncertain`, không tự gán bừa.
4. **Đối tượng sát biên:** vẽ box trong phạm vi ảnh, đánh dấu `truncated=true`. Chỉ bỏ khi không còn đủ thông tin để nhận diện theo guideline.
5. **Che khuất một phần:** nếu vẫn nhận diện được đối tượng và suy ra extent hợp lý, dùng box bao phủ **toàn bộ extent ước lượng theo quy ước dự án**, đánh dấu `occluded=true`; không rút box theo phần mask còn nhìn thấy một cách máy móc. Trường hợp extent quá bất định thì đánh dấu `ignore / needs_review` theo quy tắc nhất quán.
6. **Che khuất hoàn toàn:** duy trì *identity* trong metadata nếu nối lại được đáng tin cậy, nhưng **không xuất box giả cho frame mà vật thể hoàn toàn không nhìn thấy** vào GT đánh giá detection/tracking 2D. Đặt trạng thái `outside / not visible` trong CVAT hoặc cờ tương đương; khi tái xuất hiện, nối cùng ID chỉ nếu có bằng chứng.
7. **Đứng yên:** phương tiện vẫn là đối tượng cần gán nhãn detection/tracking; chỉ bài toán **đếm lượt qua line** mới loại việc đứng yên chưa đi qua vạch.
8. **Class theo track:** một đối tượng duy trì `class_id` nhất quán. Nếu các frame bất đồng, mở review, không tự bỏ phiếu khi hình ảnh mơ hồ.
9. **ID:** duy nhất **trong phạm vi một video**, bắt đầu từ 1; không tái sử dụng một ID cho đối tượng khác; không yêu cầu ID liên thông giữa các camera/video.
10. **Hợp nhất / tách track:** chỉ merge khi chắc là cùng đối tượng; không merge vì hai box gần nhau. Nếu có bằng chứng ID Switch thì chỉnh **tất cả đoạn sau thời điểm chuyển ID**, tránh sửa một frame đơn lẻ.

### 2.3. Chuẩn bounding box

- Hệ tọa độ chuẩn nội bộ: pixel gốc của **canonical frame sau khi xử lý rotation**, top-left `(x1,y1)` và bottom-right `(x2,y2)`.
- Ràng buộc: `0 ≤ x1 < x2 ≤ W`, `0 ≤ y1 < y2 ≤ H`.
- Box không được âm, NaN hoặc vượt biên; sử dụng tọa độ float cho dữ liệu trung gian.
- **Không đưa mask SAM2 thành GT bbox một cách tự động.** Mask thường chỉ bao phần **đang nhìn thấy**, dễ làm box co lại ở vùng bị che khuất.
- Mask được giữ ở `intermediate/` làm bằng chứng và hỗ trợ sửa; **GT bắt buộc** trong đề tài là box + class + tracking ID, **không bắt buộc** mask segmentation.

### 2.4. Trường dữ liệu cho từng đối tượng/frame

```json
{
  "video_id": "hust_001",
  "frame_idx": 125,
  "timestamp_ms": 12500,
  "track_id": 17,
  "class_id": 1,
  "bbox_xyxy": [120.5, 210.0, 174.2, 325.0],
  "occluded": false,
  "truncated": false,
  "ignore": false,
  "annotation_status": "needs_review",
  "source": ["yolo", "botsort", "sam2"],
  "detector_confidence": 0.74,
  "quality_flags": [],
  "reviewer": null
}
```

> Trường `detector_confidence` chỉ là điểm số của detector. Không dùng nó như xác suất nhãn GT đúng. Sau review, `annotation_status = verified` và ghi `reviewer`, `review_time`, `revision_id` trong hệ thống audit; **không ép confidence GT = confidence của YOLO**.

---

## 3. Thiết kế benchmark GT: tránh tốn công mà vẫn chấm đúng

### 3.1. Hai cấp dữ liệu đánh giá

**Cấp A — Gold MOT/Detection Test (được dùng để báo cáo metric chính):**

- Ưu tiên **đoạn liên tục** được con người kiểm tra **100% các frame thuộc đoạn**.
- Đảm bảo có mẫu ở **cả 5 địa điểm**, nhiều mức mật độ, có cảnh che khuất và đối tượng nhỏ.
- Chốt **canonical evaluation FPS**, ví dụ thử **10 FPS** cho pilot; nếu tài nguyên đánh nhãn đủ thì mở rộng lên 15/30 FPS. Đây là **FPS của benchmark**, không phải lời khẳng định FPS video gốc.
- Với mỗi đoạn test, đánh nhãn **tất cả đối tượng thuộc 5 lớp trên toàn bộ frame của đoạn**, kể cả frame detector bỏ sót. Tracking ID phải thống nhất xuyên chuỗi.
- Có thể chọn **20–30 giây liên tục mỗi video** làm pilot đầu (13 đoạn), sau đó ưu tiên mở rộng đến **toàn video** tại FPS benchmark đã chốt nếu đủ nguồn lực. Cần khóa trước thời điểm chọn các đoạn để tránh chọn theo kết quả mô hình nghiên cứu.
- Nếu chỉ gán GT tại 10 FPS: phải ghi rõ HOTA/IDF1/IDSW được tính trên **benchmark 10 FPS**, không được quảng cáo là đánh giá đầy đủ ở video 30 FPS. Mô hình có thể chạy trên video gốc, nhưng phải ánh xạ prediction về đúng frame GT để chấm.

**Cấp B — Full-video Flow Test (đánh giá bài toán đếm):**

- Dùng **toàn thời lượng 13 video**, xác định vạch đếm/ROI và quy tắc đi qua vạch.
- Human verify riêng sự kiện `object crosses line` theo **thời gian**, **class**, **direction** và (nếu cần) `track_id`.
- Có thể không phải vẽ box cho từng frame toàn video chỉ để tính **sai số đếm**, nhưng phải kiểm tra sự kiện đếm xuyên suốt video; kiểm tra cả trường hợp xe bị bỏ sót.
- Kết quả **count ground truth** không được sinh trực tiếp từ cùng tracker rồi dùng chính tracker đó để chấm.

> **Nếu muốn báo cáo HOTA/IDF1 trên tất cả 13 video toàn thời lượng**, bắt buộc có GT các frame theo đúng chuỗi và FPS đánh giá đã tuyên bố. Gold clip ngắn không thể đại diện cho kết quả tracking trên toàn thời lượng nếu không ghi rõ phạm vi.

### 3.2. Quy tắc chọn đoạn Gold, tránh thiên lệch

1. Tạo manifest, thống kê duration/FPS trước.
2. Chọn đoạn bằng **timestamp cố định hoặc random seed đã lưu**, phân tầng theo site và crowd level **quan sát độc lập**.
3. Bổ sung đoạn khó (che khuất, giao cắt, xe nhỏ) như **stress-test subset** riêng, không đánh tráo với sample ngẫu nhiên.
4. Chốt danh sách `gold_segments.csv` trước khi chạy thử nghiệm detector/tracker cần đánh giá.
5. Không loại những clip YOLO label kém; cảnh khó là phần quan trọng nhất của test.

Mẫu `gold_segments.csv`:

```csv
video_id,segment_id,start_ms,end_ms,benchmark_fps,selection_reason,split
hust_001,hust_001_a,30000,60000,10,uniform_pilot,test_gold
```

Dòng trên chỉ là **ví dụ schema**, không phải thông tin đo được từ video.

---

## 4. Kiến trúc pipeline pseudo-label

```text
                      ORIGINAL 13 VIDEOS (READ-ONLY)
                                  |
                       Manifest + decode + audit
                                  |
                   Canonical frames + PTS mapping
                                  |
                   +--------------+--------------+
                   |                             |
           YOLO detector A                YOLO detector B
        (high recall proposals)          (optional, independent)
                   |                             |
                   +--------------+--------------+
                                  |
                     Merge + class mapping
                                  |
                       BoT-SORT / ByteTrack
                         Initial tracklets
                                  |
                  Keyframe prompts + SAM 2.1
                      Video mask propagation
                                  |
             Detector/Tracker/SAM agreement checks
                                  |
               Temporal QC + Uncertainty queue
                                  |
          VLM image review (optional; cannot approve GT)
                                  |
                      CVAT human correction
                                  |
                 Independent QC + Gold approval
                                  |
               CANONICAL VERIFIED GROUND TRUTH
                      /             |            \
               COCO Detection  Multi-Class MOT   Flow events
                      \             |            /
                     Evaluation + frozen release
```

### 4.1. Module 1 — YOLO: sinh candidate có recall cao

**Mục tiêu:** giảm **missed objects** trước khi tối ưu độ chính xác box.

- Chọn detector đủ mạnh, pretrained trên dữ liệu giao thông phổ biến; ghi chính xác checkpoint/version/license.
- Thử 2–3 kích thước input trên pilot, ví dụ `imgsz=960/1280` nếu GPU đáp ứng. Với video 480px bề ngang, **upscale không tạo chi tiết mới**, nên chỉ giữ cấu hình nếu đo được Recall tốt hơn trên gold pilot.
- Không cắt frame quá mạnh làm mất ngữ cảnh. Có thể thử **tiling + overlap** trên clip đối tượng nhỏ, rồi merge dựa trên NMS/WBF, kiểm tra duplicate ở ranh giới tile.
- Ban đầu dùng mức `conf` tương đối thấp, ví dụ `0.10–0.25` **chỉ để sinh candidates**, rồi đo trên pilot và chọn theo recall. Không coi ngưỡng này là ngưỡng accept GT.
- Chạy thêm detector B độc lập nếu thấy detector A bỏ sót cùng kiểu đối tượng; lưu **disagreement** để review.
- Ánh xạ class COCO sang taxonomy dự án: `person→pedestrian` **chỉ sau khi loại người đang ngồi trên xe**, `motorcycle→motorcycle`, `car→car`, `bus→bus`, `truck→truck`.
- Xe đạp không đưa vào một trong năm lớp; giữ candidate trong nhánh kiểm tra/ignore nếu cần.

**Output:** `predictions/yolo_raw/{video_id}.jsonl`, chứa full candidates, confidence, raw class và original model name.

### 4.2. Module 2 — Tracker ban đầu: BoT-SORT và ByteTrack

- Dùng BoT-SORT làm một baseline gán ID; chạy ByteTrack để phát hiện **khác biệt liên kết ID** ở đoạn đông đúc.
- Tạo `initial_track_id` cục bộ theo video. Chú ý liên kết class theo **track**, không nhận class ngẫu nhiên từ từng detection.
- Với video rung/camera di động, cân nhắc GMC hoặc ReID theo tài nguyên thực tế, **không mặc định tính năng ReID đã bật**.
- Lưu raw tracks của từng tracker riêng để so sánh; **không ghi đè**.
- Review ưu tiên những đoạn: một ID đột nhiên nhảy xa, hai ID đổi chỗ, track mất rồi xuất hiện lại, một ID đổi từ motorcycle sang car.

**Output:** `predictions/tracker_botsort/{video_id}.jsonl`, `predictions/tracker_bytetrack/{video_id}.jsonl`.

### 4.3. Module 3 — SAM2.1: mask propagation hỗ trợ tracking

**Mục tiêu:** tận dụng temporal mask để bám vật thể và gợi ý vị trí box trong đoạn khó, **không tự coi SAM2 là nguồn ID đúng tuyệt đối**.

Quy trình:

1. Chia video thành các **window liên tục ngắn**, thử `4–8 giây/window` trong pilot; sử dụng overlap `1–2 giây` để kiểm tra nối chuỗi. Kích thước cuối dựa trên VRAM, mật độ đối tượng và độ dài video.
2. Trong frame đầu window và các frame tái khởi tạo, lấy `bbox` từ YOLO + tracker làm **box prompt** (`add_new_points_or_box`).
3. Duy trì mapping riêng `sam_object_id ↔ candidate_track_id`; **không** mặc định ID mà SAM2 trả ra bằng global ID cuối cùng.
4. Propagate bằng `propagate_in_video`. Bổ sung prompt cho đối tượng mới khi detector phát hiện nó xuất hiện sau frame đầu (API hiện hành hỗ trợ thêm đối tượng sau khi propagation bắt đầu).
5. Gặp mask biến dạng, tràn sang xe khác, co lại bất thường, nhảy xa, hoặc object overlap nặng: dừng đoạn local, gắn cờ; dùng box/point bổ sung ở keyframe và propagate lại cục bộ.
6. So sánh box từ mask với YOLO box; **độ bất đồng lớn là tín hiệu cần review**, không phải quy tắc chọn tự động một trong hai.
7. Tại biên window, nối track chỉ khi class + vị trí + hình dáng/quỹ đạo phù hợp; các trường hợp không chắc phải đưa vào review.

**Vì sao không chỉ dùng YOLO + SAM2?** YOLO có thể miss đối tượng; SAM2 có thể drift/identity swap khi hai xe giống nhau giao cắt. Tracker khởi tạo và QA thời gian giúp **đề xuất** ID, nhưng human vẫn phải chốt.

**Output:** `predictions/sam_masks/`, `predictions/fused_proposals/`, danh sách đoạn SAM2 drift.

### 4.4. Module 4 — Fusion / confidence / uncertainty

Không tự đặt một công thức “confidence tổng = 90% chính xác” nếu chưa hiệu chuẩn trên dữ liệu đã duyệt. Thay vào đó:

| Tín hiệu | Khi đáng tin hơn | Khi cần review |
|---|---|---|
| YOLO detection | Detector độc lập cùng phát hiện, class ổn định | Chỉ 1 detector thấy, conf thấp, rất nhỏ |
| Temporal agreement | Liền mạch, box/diện tích thay đổi có thể giải thích | Đột ngột nhảy tâm, tăng/giảm size bất thường |
| SAM2 agreement | Mask bám cùng đối tượng, không tràn sang đối tượng khác | Mask co/trôi, chập 2 người/2 xe |
| Tracking agreement | BoT-SORT và ByteTrack liên kết giống nhau | Hai tracker cho ID khác nhau sau occlusion |
| Context | Class rõ ràng nhiều frame | Người ngồi trên xe, bus/truck/van khó phân biệt |

**Gắn trạng thái**:

- `auto_candidate`: nhãn model đề xuất, **chưa** được tính là GT.
- `high_priority_review`: có nguy cơ ID switch / FN / class confusion / missing object.
- `low_priority_review`: ổn định qua nhiều frame, chỉ cần review nhanh.
- `verified`: human đã kiểm tra đúng theo guideline.
- `ignored`: đã được xem nhưng nằm ngoài phạm vi benchmark hoặc quá bất định theo chính sách.
- `rejected`: label sai đã bị loại.

Có thể xây `review_score` theo rule để **xếp ưu tiên**, nhưng tên rõ là `priority_score`, không phải `probability_correct`.

### 4.5. Module 5 — VLM hỗ trợ review, không quyết định cuối

Dùng VLM **có nhận đầu vào hình ảnh** trên một crop lớn vừa đủ ngữ cảnh và 3–5 frame liên tiếp khi:

- Nghi vấn `motorcycle` vs `bicycle` / `car` vs `truck` / `bus` vs xe khách nhỏ.
- Người đang đi bộ hay người đang ngồi trên phương tiện.
- Hai track có thể là cùng đối tượng sau một đợt che khuất.
- Ảnh mờ/xa, nghi vấn false positive.

**Prompt mẫu:**

```text
Bạn là trợ lý QA annotation giao thông. Hãy xem 5 frame liên tiếp và
crop có kèm ngữ cảnh. Taxonomy chỉ gồm pedestrian, motorcycle, car,
bus, truck; các đối tượng ngoài phạm vi phải ghi out_of_scope.
Trả về: proposed_class, visible_evidence, uncertainty_reason,
need_human_review. Không tự khẳng định cùng tracking_id nếu không có
bằng chứng liên tục trong chuỗi frame. Nếu không đủ thông tin, trả
về unknown. Không thêm bất kỳ đối tượng nào không thấy trong ảnh.
```

**Output:** file `review/vlm_suggestions.jsonl`. Không cho VLM ghi trực tiếp vào GT đã khóa. Lưu model/version và input frame để audit.

---

## 5. Automatic Quality Control: phát hiện lỗi có hệ thống

QC phải chạy ít nhất sau `fused_proposals` và sau mỗi lần export từ CVAT.

### 5.1. QC cấp frame (Detection/Class)

| Lỗi | Rule phát hiện | Phản ứng |
|---|---|---|
| Invalid box | `x1>=x2`, ngoài ảnh, NaN | Block export, sửa ngay |
| Duplicate | Hai box cùng class chồng nhiều và cùng quỹ đạo | Review; không xóa nếu là hai vật thể thực |
| Missing detection | Bối cảnh có chuyển động nhưng không có box; YOLO A/B bất đồng; SAM mask còn | Review frame và các frame lân cận |
| False class | Class dao động trên 1 track; class lạ ngoài taxonomy | Human/VLM review |
| Small object | Kích thước quá nhỏ theo ngưỡng từ pilot | Tăng độ ưu tiên review; không xóa mặc định |
| Edge cases | Bbox sát biên / occluded / truncated | Review theo policy |

### 5.2. QC cấp track (MOT)

Đối với `track_id` qua các frame, tính:

- Khoảng dịch chuyển tâm đã chuẩn hóa theo `bbox size` và `Δt`.
- Thay đổi `bbox area` và aspect ratio theo thời gian.
- Thời gian track bị đứt, số lần biến mất rồi xuất hiện lại.
- Số lần class khác mode class của track.
- Số lần một ID đồng thời ở hai box khác nhau cùng frame (**lỗi cứng**).
- Hai ID đổi thứ tự/đổi hướng nghi ngờ ở đoạn che khuất.
- Disagreement BoT-SORT/ByteTrack hoặc SAM mask/YOLO detection.
- Độ tương đồng appearance/ReID trước-sau đoạn khuất nếu tính được.

**Không sử dụng một ngưỡng pixel/frame cố định cho mọi video**. Quy tắc chuyển động cần xét độ phân giải, FPS, camera motion, tốc độ đối tượng và perspective.

Gắn `issue_code` theo chuẩn:

```text
INVALID_BOX
MISSING_OBJECT
DUPLICATE_BOX
WRONG_CLASS
CLASS_FLIP
POSSIBLE_ID_SWITCH
TRACK_FRAGMENTATION
TRACK_MERGE
SAM_DRIFT
OCCLUSION_UNCERTAIN
OUT_OF_SCOPE_AMBIGUOUS
SUSPECTED_FALSE_POSITIVE
```

Một issue cần có: `video_id`, frame/time range, affected IDs, evidence, severity, status, assignee, resolution.

### 5.3. Review **cả frame âm tính**

Bắt buộc kiểm tra ngẫu nhiên các frame không có box hoặc có ít box, vì đây là nơi **false negative** bị ẩn. Trong pilot nên ưu tiên:

- Một số frame được lấy **ngẫu nhiên không phụ thuộc confidence**.
- Frame đầu/cuối các clip, giao lộ/cổng trường đông, các thời điểm thay đổi mật độ.
- Những vùng xa và sát mép, xe máy nhỏ đi nối đuôi nhau.
- Đoạn có đối tượng đi vào/ra frame nhưng tracker không sinh track mới.

Đây là bước quan trọng nhất để dataset không trở thành “GT do YOLO nhìn thấy gì thì có nấy”.

---

## 6. Human annotation và QA bằng CVAT

### 6.1. Cấu hình CVAT

- Mỗi `video_id` là một task riêng hoặc nhiều job cùng task nếu dài; giữ một hệ ID xuyên suốt video khi xuất GT.
- Mode: **Video Track / Rectangle**. Label: chính xác 5 lớp.
- Attributes: `occluded`, `truncated`, `ignore`, `review_status`, `uncertainty_reason`; tùy phiên bản CVAT có thể lưu một số thuộc tính native.
- Import pseudo-label sau khi **convert đúng format**; không giả định JSONL nội bộ import thẳng được.
- Các track có nhiều frame nên dùng keyframes/interpolation để giảm thao tác, nhưng **frame trung gian vẫn phải được rà soát**, nhất là khi xe đổi hướng/che khuất.
- Khi object đi ra ngoài ảnh, đánh dấu `outside` thay vì kéo box ma ra những frame tiếp theo.
- **Merge/Split track** khi review có bằng chứng; kiểm tra lại từ đầu đến cuối đoạn bị ảnh hưởng.
- Tạo `review_issue_list.csv` để reviewer nhảy thẳng tới đoạn lỗi trước, nhưng sau đó vẫn rà soát full gold clip.

### 6.2. Thứ tự thao tác của human reviewer

1. Xem video không box (scrub nhanh) để có cảm giác số lượng đối tượng và tuyến chuyển động.
2. Xem video có overlay YOLO/BoT-SORT/SAM2, kiểm tra tất cả track chính.
3. **Bổ sung missed objects trước** (nếu thiếu object, mọi bước sửa track sau đó đều có thể bị lệch).
4. Xóa false positive, sửa class, điều chỉnh bbox.
5. Sửa ID switch, track merge, track fragmentation; rà toàn bộ đoạn quanh thời điểm lỗi.
6. Check occlusion/entry/exit/edge cases.
7. Review xen kẽ những frame âm tính hoặc có ít detection.
8. Ghi `review_status=verified` sau khi xem đủ chuỗi liên quan.
9. Export và chạy QC kỹ thuật tự động.
10. Người thứ hai audit độc lập mẫu; sửa khác biệt và đóng issue.

**Không chỉ review keyframe rồi mặc định interpolation đúng.** Với tracking đánh giá trên 10 FPS, mọi frame thuộc Gold phải có annotation hợp lệ và được kiểm tra ở mức phù hợp; đoạn occlusion/ID switch cần xem từng frame.

### 6.3. Phân cấp độ khó để phân bổ công sức

| Cấp | Ví dụ | Cách review |
|---|---|---|
| A — dễ | Đối tượng to, không che khuất, track liền mạch | Review nhanh theo track + spot-check |
| B — trung bình | Chồng lấn nhẹ, biến đổi kích thước, class khó | Xem nhiều keyframe và frame quanh thay đổi |
| C — khó | Xe dày đặc, bị khuất hoàn toàn, đổi hướng/ID | Frame-by-frame trong khoảng nghi vấn, reviewer thứ hai |

### 6.4. Reviewer và audit

- **Annotator:** sửa GT.
- **Reviewer 2:** xem độc lập ít nhất **10% thời lượng Gold** rải đều các địa điểm/mức độ khó **và toàn bộ issue nghiêm trọng** (`POSSIBLE_ID_SWITCH`, `MISSING_OBJECT`, `SAM_DRIFT`, `CLASS_FLIP`). Tỷ lệ 10% là **mức khởi đầu đề xuất**, tăng nếu tỷ lệ lỗi cao.
- **Adjudicator:** chốt những bất đồng về class, box, track và thay đổi guideline nếu cần; log mọi quyết định có ảnh minh họa.
- 100% Gold frame được annotator rà soát; random audit của reviewer 2 **không thay thế** việc này.
- Nếu chỉ có một người, làm hai lượt review tách thời điểm, ngẫu nhiên hóa đoạn rà lại và lưu blind-audit để giảm thiên lệch; ghi rõ không có kiểm duyệt độc lập.

---

## 7. Gán nhãn Traffic Flow riêng, không suy diễn từ Detection GT

### 7.1. Thiết lập vùng quan sát

Cho từng video:

- Khai báo `roi_polygon` nếu chỉ đếm khu vực nhất định.
- Vẽ một hoặc vài `count_line`: hai điểm theo **pixel của canonical frame**.
- Định nghĩa **direction A→B/B→A** theo hai phía của vạch; lập ảnh minh họa.
- Chọn điểm đại diện của phương tiện (ví dụ `bottom_center` cho người/xe, hoặc một điểm mặt đất ước lượng khác) **thống nhất qua toàn bộ benchmark**.
- Dùng vùng đệm/hysteresis và yêu cầu đi qua rõ ràng để không đếm lặp khi dừng/rung quanh vạch.

### 7.2. Quy tắc đếm

- Một đối tượng đi qua vạch theo một hướng: một sự kiện. Nếu quay đầu đi qua lại, đó có thể là sự kiện mới theo quy tắc đã chốt.
- Không đếm phương tiện chỉ xuất hiện trong frame hoặc đang đứng một bên vạch.
- Không đếm người ngồi trên xe máy như pedestrian.
- Với vehicle chỉ thấy một phần ở rìa ROI, chỉ đếm khi có bằng chứng vượt qua line.
- Những sự kiện mơ hồ do occlusion cần human xác nhận bằng chuỗi trước/sau và đánh dấu uncertainty; không ép VLM đoán.

Schema file `gt/flow_events.csv`:

```csv
video_id,event_id,event_time_ms,class_id,direction,line_id,verified,reviewer,remarks
hust_001,1,23800,1,A_to_B,line_1,true,reviewer_01,example_only
```

Dòng này là ví dụ về cấu trúc, không phải sự kiện đã phát hiện.

**Metric:** count theo lớp/hướng/video, MAE, relative count error, direction accuracy (nếu có GT hướng) và phân tích trường hợp double-count/missed-count.

---

## 8. Thiết kế định dạng GT và xuất dữ liệu

### 8.1. Định dạng chuẩn nội bộ

Giữ **một nguồn sự thật (single source of truth)** dạng JSONL/Parquet (box, class, ID, timestamps, flags, provenance), được build từ export CVAT đã duyệt. Không sửa riêng lẻ COCO và MOT khiến nhãn bị lệch nhau.

### 8.2. COCO Detection

- Mỗi canonical frame dùng làm test là một `image` có `image_id`, `file_name`, `width`, `height`, `video_id`, `frame_idx`.
- `annotations`: `bbox=[x,y,width,height]`, `category_id`, `area`, `iscrowd`, `id`; có thể thêm `track_id` thành field mở rộng để truy vết, nhưng không phụ thuộc vào field mở rộng khi evaluator chuẩn COCO không đọc nó.
- `categories`: đúng 5 class cố định; category IDs chỉ cần nhất quán với evaluator và model adapter.
- `ignore`/crowd/không đủ thông tin phải xử lý theo chính sách benchmark, **không lạm dụng** `iscrowd=1` cho mọi trường hợp khó.

### 8.3. Multi-class MOT

Ưu tiên xuất **MOT kiểu CVAT có class và visibility** rồi chuyển sang định dạng evaluator tương thích:

```text
frame_id, track_id, x, y, w, h, mark, class_id, visibility, unused
```

- `frame_id`: từ **1** theo frame canonical (lưu mapping về source PTS).
- `track_id`: từ **1**, duy nhất trong video.
- `mark`: GT valid/ignored theo quy ước exporter/evaluator.
- `class_id`: mapping 5 lớp **có version**; cần kiểm tra ID của CVAT xuất ra có lệch 0/1 không.
- `visibility`: dùng được nếu được annotate, **không bịa tỷ lệ visibility** nếu chưa có.
- `unused`: thường điền `-1` theo format cụ thể.

**Cảnh báo quan trọng:** Một số MOTChallenge/TrackEval setting gốc dành cho **pedestrian-only**. Đề tài 5 lớp phải cấu hình/convert đúng **multi-class evaluation**, hoặc tách từng class rồi aggregate đúng quy tắc. **Không** đưa thẳng file nhiều lớp vào evaluator MOT17 mặc định và tin kết quả.

### 8.4. Kiểm tra consistency giữa formats

- COCO và MOT có cùng số đối tượng hợp lệ trên cùng tập frame, sau khi áp đúng ignore policy.
- Box COCO và MOT khớp tọa độ pixel.
- `video_id`, `frame_idx`, `timestamp` khớp frame thật.
- Không mất ID hay remap class khi export.
- Phân biệt object-level `track_id` với COCO annotation `id` duy nhất theo frame.

---

## 9. Checklist nghiệm thu Ground Truth

### 9.1. Tiêu chí kỹ thuật **bắt buộc (hard gates)**

- [ ] Đủ **13 video** trong manifest; SHA256, codec, FPS, duration và rotation đã xác nhận.
- [ ] Tập Gold đã chốt danh sách segment, FPS, frame mapping và policy **trước khi đánh giá mô hình nghiên cứu**.
- [ ] Đúng 5 class; các object ngoài phạm vi được xử lý nhất quán.
- [ ] **100% Gold frames** đã qua vòng kiểm tra của annotator; tất cả severe issues đã đóng.
- [ ] Không có invalid box, frame index sai, class ID ngoài taxonomy.
- [ ] Không có 2 box với cùng `(video_id, frame_idx, track_id)`.
- [ ] Tracking ID không bị tái sử dụng cho hai đối tượng khác nhau; mọi nghi vấn ID switch được xử lý hoặc được ghi ngoại lệ rõ ràng.
- [ ] `ignore / occlusion / outside / class ambiguous` được ghi và xuất đúng policy.
- [ ] Random negative-frame review hoàn tất để tìm missed objects.
- [ ] Có audit độc lập và log thống kê lỗi trước/sau sửa.
- [ ] COCO/MOT/Flow events nhất quán; evaluator smoke test chạy được.
- [ ] GT được version hóa, đóng băng và chỉ có release chính thức được dùng để báo cáo metric.

### 9.2. KPI chất lượng đề xuất (đo trên audit, **không phải cam kết model tự đạt**)

| KPI | Cách đo | Mục tiêu đề xuất |
|---|---|---|
| Completeness | Trên sample kiểm tra độc lập, đếm cả object bị bỏ sót | Hướng đến recall GT ≥ 99% đối với **đối tượng rõ ràng, có thể gán nhãn**; report cả trường hợp mơ hồ |
| Class correctness | Số nhãn class đúng / tổng nhãn audit | Hướng đến ≥ 99% với đối tượng phân định được |
| Box agreement | So với box vẽ độc lập bởi reviewer 2 | Báo cáo median/p10 IoU; rà lại các trường hợp IoU thấp theo mức độ che khuất |
| ID consistency | Reviewer rà ID switch trong các Gold clip, nhất là đoạn C | **0 known unresolved ID switches** trong Gold release |
| Issue closure | Severe issues đã được sửa / tổng severe issues | 100% |
| Frame integrity | Box và timestamp map đúng | 100% hard-gate validation pass |

**Không ghi “GT đạt 99%” chỉ vì model confidence 0.99.** KPI phải có cách lấy mẫu, số lượng mẫu, reviewer, khoảng tin cậy hoặc ít nhất số lỗi đếm được. Nếu chưa đạt KPI, tiếp tục review hoặc ghi rõ giới hạn benchmark.

### 9.3. Kiểm tra liên chủ thể / tránh bias

- Một phần gold scene được **annotate lại từ video không overlay pseudo-label** để đo omission bias.
- Kiểm tra FN ở các vùng xa, kích thước nhỏ, người đi bộ và phương tiện bị che khuất.
- Nếu detector xây pseudo-GT cũng cùng họ với model đem đánh giá, bước **blind audit** càng quan trọng để tránh đánh giá ưu ái lỗi của chính detector.

---

## 10. Cấu trúc thư mục và bộ script cần xây dựng

```text
traffic-gt/
├── README.md
├── PLAN_GAN_NHAN_GROUND_TRUTH_13_VIDEO_TU_QUAY.md
├── configs/
│   ├── classes.yaml                 # mapping 5 lớp + quy tắc ignore
│   ├── annotation.yaml              # models, fps, thresholds, segmentation windows
│   └── evaluation.yaml              # frame sampling và eval policy
├── data/
│   ├── raw/                        # 13 video nguyên bản, read-only
│   │   ├── hust/  neu/  huce/  vutm/  ptit/
│   ├── canonical/                  # bản decode/rotation đã chuẩn hóa
│   ├── frames/                     # frames benchmark + frame index mapping
│   ├── manifest.csv
│   └── gold_segments.csv
├── predictions/
│   ├── yolo_raw/
│   ├── tracker_botsort/
│   ├── tracker_bytetrack/
│   ├── sam_masks/
│   └── fused_proposals/
├── review/
│   ├── cvat_import/
│   ├── review_issues.csv
│   ├── vlm_suggestions.jsonl
│   ├── cvat_exports/
│   └── audit_log.csv
├── gt/
│   ├── canonical_annotations.jsonl
│   ├── coco_detection.json
│   ├── mot_multiclass/
│   ├── flow_events.csv
│   └── RELEASE_MANIFEST.json
├── reports/
│   ├── dataset_audit.md
│   ├── contact_sheets/
│   ├── pilot_results.md
│   ├── annotation_quality_report.md
│   └── evaluation_smoke_test.md
└── scripts/
    ├── 00_inventory.py
    ├── 01_extract_and_map_frames.py
    ├── 02_yolo_candidates.py
    ├── 03_tracker_baselines.py
    ├── 04_sam2_propagation.py
    ├── 05_fuse_and_flag.py
    ├── 06_export_to_cvat.py
    ├── 07_import_cvat_review.py
    ├── 08_validate_gt.py
    ├── 09_export_coco_mot.py
    ├── 10_annotation_audit.py
    └── 11_eval_smoke_test.py
```

**Chú ý:** Đây là **cấu trúc dự kiến cần hiện thực**, không phải tuyên bố đã có sẵn code chạy được.

### 10.1. Config mẫu

```yaml
project:
  name: hanoi_university_gate_test_gt
  seed: 2026
  test_only: true

classes:
  0: pedestrian
  1: motorcycle
  2: car
  3: bus
  4: truck

evaluation:
  pilot_fps: 10           # chỉ thử nghiệm, chốt sau audit
  gold_sampling: continuous
  flow_events_full_video: true

yolo:
  conf_candidates: 0.15   # chỉ để tìm proposal, không dùng làm quality cutoff GT
  imgsz_candidates: [960, 1280]
  nms_iou: 0.6

tracking:
  primary: botsort
  secondary: bytetrack
  class_consistency_review: true

sam2:
  checkpoint: sam2.1_hiera_small    # tùy VRAM; có thể đổi theo pilot
  window_seconds: 6
  overlap_seconds: 1
  reinitialize_on_drift: true

quality_control:
  reject_invalid_boxes: true
  review_class_flips: true
  review_disagreeing_trackers: true
  sample_empty_frames: true
  save_all_proposals: true

release:
  require_human_verification: true
  block_if_open_severe_issues: true
  freeze_versions: true
```

---

## 11. Lộ trình triển khai theo pha và đầu ra

| Pha | Việc cần làm | Deliverable / Exit gate |
|---|---|---|
| **P0 — Inventory & Policy** | Tải 13 video, manifest, hash, thumbnails, định nghĩa taxonomy, box, occlusion, ignore | `manifest.csv`, `annotation_guideline.md`, thống kê FPS/duration |
| **P1 — Pilot Gold** | Chọn đoạn thử đại diện 5 site, làm GT thủ công trước và thử 2 detector / 2 tracker | Gold nhỏ để **đánh giá chất lượng công cụ hỗ trợ annotation**, không tinh chỉnh mô hình nghiên cứu |
| **P2 — Auto proposals** | YOLO high recall + BoT-SORT/ByteTrack trên toàn dữ liệu cần gán | Raw candidates và tracklets, không overwrite |
| **P3 — SAM2 refinement** | Propagate mask theo window, thêm object mới, so sánh detection/tracker | Fused proposals + drift/uncertainty flags |
| **P4 — CVAT review** | Human sửa missing, false positive, class, box, ID; review cả negative frames | Pseudo → verified annotations; QA issues đã giải quyết |
| **P5 — Independent audit** | Review độc lập theo stratified sampling, stress cases, blind annotation | `annotation_quality_report.md`, đạt hard gates |
| **P6 — Counting GT** | Chốt line/ROI, annotate crossing events từ toàn video | `flow_events.csv` verified |
| **P7 — Export & freeze** | Canonical JSONL → COCO/MOT + event GT; smoke test evaluator | `gt/v1.0`, checksum, release note; **đóng băng** |

### P1 nên làm gì đầu tiên?

Bắt đầu bằng **1 đoạn khoảng 20–30 giây tại mỗi địa điểm (5 đoạn)**, cố gắng có ít nhất một đoạn đông và một đoạn ít xe trong toàn tập thử. Ở các đoạn này:

1. Vẽ GT thủ công **trước hoặc blind** so với nhãn YOLO.
2. Chạy YOLO A/B, ByteTrack/BoT-SORT, SAM2.
3. Đo: FN, FP, class confusion, IoU so với Gold và ID switch trong đoạn thử.
4. So sánh cả **thời gian sửa nhãn** của hai workflow: `YOLO + tracker` và `YOLO + tracker + SAM2`.
5. **Chỉ giữ SAM2 ở những cảnh nó thực sự giúp giảm công hoặc tăng chất lượng**; ở trường hợp dense objects nhỏ, nhiều mask drift, chạy SAM2 toàn bộ có thể phản tác dụng.
6. Đóng băng pipeline annotation (checkpoint, config, review guideline) trước khi mở rộng toàn bộ test.

### Thứ tự ưu tiên nếu thiếu GPU hoặc thiếu thời gian

1. **Đảm bảo GT được human verify**; đây là ưu tiên tuyệt đối.
2. YOLO high recall + BoT-SORT → CVAT: pipeline tối thiểu.
3. QC tự động + random negative frames: tăng độ tin cậy nhiều hơn việc thêm một model phức tạp mà không review.
4. Chỉ dùng SAM2 cho **mẫu khó / đoạn che khuất** nếu chạy hết video quá nặng.
5. Dùng VLM ở các trường hợp class ambiguity, không chạy VLM trên mọi box.
6. Nếu chưa đủ công gán toàn bộ frame, chỉ công bố metric trên Gold continuous segments; Flow events vẫn có thể annotate trên toàn video.

---

## 12. Nghiệm thu thử nghiệm và báo cáo nghiên cứu

### 12.1. Ghi rõ giao thức đánh giá

**Detection / Classification**

- COCO AP@[.50:.95], AP50, AP theo từng lớp, Precision/Recall theo ngưỡng đã chọn từ public validation.
- Báo cáo theo địa điểm, kích thước đối tượng, mức che khuất (nếu có GT attribute đáng tin cậy).
- Matching prediction-GT và ignore regions theo đúng chính sách benchmark.

**Tracking**

- HOTA, IDF1, IDSW, MOTA; theo từng class và tổng hợp.
- Frame rate và phạm vi video của GT phải được nêu rõ.
- ID không phải nhãn toàn cục giữa các video; evaluator reset theo sequence.
- Nếu chỉ có Gold subset, chỉ chấm tracking trên Gold subset.

**Traffic Flow**

- Số lượt qua vạch theo class × direction × video.
- MAE, absolute/relative error; phân tích double-count và missed-count.
- Sự kiện GT được xác minh **độc lập** với hệ thống tracking cần đánh giá.

### 12.2. Ablation liên quan việc tạo GT (không trộn với model nghiên cứu)

Để chứng minh pipeline annotation tốt hơn, so sánh **chất lượng/chi phí gán nhãn**, không dùng pseudo-label tự chấm pseudo-label:

| Cấu hình tạo nhãn | FN/FP trên blind Gold | IDSW/fragmentation trên blind Gold | Phút human sửa / phút video |
|---|---|---|---|
| YOLO only | Đo thực nghiệm | Không có ID | Đo |
| YOLO + BoT-SORT | Đo | Đo | Đo |
| YOLO + BoT-SORT + SAM2 | Đo | Đo | Đo |
| Pipeline + Temporal QA | Đo | Đo | Đo |
| Sau Human Review | Đo trên audit độc lập | Đo trên audit độc lập | Đo |

**Nếu SAM2 không cải thiện thời gian hoặc chất lượng ở pilot, loại khỏi pipeline chính và dùng có chọn lọc.** Đừng thêm model chỉ để sơ đồ nhìn nhiều hộp hơn.

### 12.3. Release manifest để tái lập

Một release GT đạt chuẩn cần lưu:

- Version: `gt-v1.0.0`.
- Danh sách video và SHA256.
- Danh sách segment, FPS/PTS mapping, class mapping, annotation guideline version.
- Version + checkpoint của annotation models (YOLO, tracker, SAM2, VLM nếu dùng).
- CVAT export version, exporter commit, script versions.
- Số frame, số instance, số unique tracks, phân bố class/site, số ignore.
- QA report: sample size, issue counts, reviewer agreement, thời điểm freeze.
- Checksum của COCO, MOT, Flow events và script kiểm chứng.

---

## 13. Rủi ro lớn nhất và cách xử lý

| Rủi ro | Hậu quả | Cách kiểm soát |
|---|---|---|
| YOLO miss xe máy nhỏ | GT thiếu, mAP bị đánh giá sai | Detector thứ hai, high-recall candidates, blind negative-frame audit |
| SAM2 bám sang xe bên cạnh | ID switch hoặc mask sai | Prompt lại tại frame khó, window ngắn, QC overlap/motion |
| Tracker đổi ID sau occlusion | HOTA/IDF1 sai | So sánh hai tracker, human track merge/split, temporal QA |
| Bbox từ mask bị co do che khuất | Box GT quá nhỏ, lệch IoU | Policy bbox nhất quán; chỉ coi SAM mask là gợi ý |
| Chỉ kiểm tra confidence cao | Systematic FN bias | Random blind frame audit, không loại conf thấp mặc định |
| VLM tự tin nhưng đoán sai | Gán nhãn class ảo | VLM chỉ gợi ý; `unknown` và human chốt |
| Video VFR/rotation sai | Track/frame lệch thời gian | `ffprobe`, canonical frame mapping với source PTS |
| CVAT import/export làm đổi ID/class | GT không nhất quán | Validation COCO–MOT–canonical và smoke test |
| Dùng test để chọn hyperparameter | Data leakage | Public validation để phát triển; freeze GT và test protocol |
| GT counting lấy từ chính tracker | Sai số đếm bị che giấu | Human verify crossing event độc lập |
| Thiếu tài nguyên gán toàn bộ frame | Metric không đại diện toàn video | Gold continuous subset có ghi phạm vi + full-video event GT |

---

## 14. Definition of Done (điều kiện kết thúc dự án gán nhãn)

**Chưa được gọi là hoàn thành** chỉ vì YOLO/SAM2 đã xuất được `.txt` hoặc video vẽ box. Chỉ hoàn thành khi:

1. **Raw videos được bảo toàn, manifest và frame mapping đầy đủ.**
2. **Annotation policy 5 lớp rõ ràng, đã xử lý class ngoài phạm vi, occlusion và ID semantics.**
3. **Gold Detection/MOT được human verify cho toàn bộ các frame trong phạm vi test đã công bố.**
4. **Mọi issue nghiêm trọng được đóng; có blind/random FN audit và QC report.**
5. **Ground-truth traffic crossing events được human verify cho video/đoạn sử dụng để chấm counting.**
6. **Xuất được COCO, multi-class MOT và flow events, chạy evaluator smoke test thành công.**
7. **GT release được khóa version, checksum và không dùng cho huấn luyện/chọn mô hình.**

**Thành phẩm cuối:** Một **external test benchmark** riêng cho video cổng trường đại học Hà Nội, gồm annotation đáng tin cậy để đánh giá **Detection, Multi-Class MOT và Traffic Flow Analysis**.

---

## 15. Tài liệu tham khảo kỹ thuật (đã đối chiếu khi lập kế hoạch)

- Meta SAM2 — repo chính thức và ví dụ video predictor: https://github.com/facebookresearch/sam2
- Ultralytics — Tracking mode, BoT-SORT/ByteTrack và cấu hình tracker: https://docs.ultralytics.com/modes/track/
- CVAT — Video track mode, keyframe/interpolation: https://www.cvat.ai/academy/track-mode
- CVAT — MOT export/import và visibility/ignored: https://docs.cvat.ai/docs/dataset_management/formats/format-mot/
- CVAT — Annotation editor và review: https://docs.cvat.ai/docs/annotation/annotation-editor/
- TrackEval — chuẩn dữ liệu và bộ công cụ đánh giá: https://github.com/JonathonLuiten/TrackEval
- TrackEval — ví dụ custom benchmark: https://github.com/JonathonLuiten/TrackEval/blob/master/docs/MOTChallenge-Official/Readme.md

> **Phạm vi tài liệu:** Đây là **kế hoạch**, chưa phải báo cáo đã chạy thành công trên toàn bộ video. Ngưỡng confidence, FPS, kích thước input và thời lượng SAM2 window là **giả thuyết triển khai cần kiểm tra ở pilot**, không phải thông số tối ưu đã được xác nhận trên bộ dữ liệu này.
