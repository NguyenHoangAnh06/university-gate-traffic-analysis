# Rà soát truck và bus trong ROI

Bản nguồn: `data/final_v268_truck_rechecked`. Bản đã sửa và kiểm tra của đợt này: `data/final_v268_truck_bus_reviewed_01`.

| Lớp | Trước đợt sửa | Sau đợt sửa |
|---|---:|---:|
| truck | 865 | 843 |
| bus | 1.247 | 958 |

Có 399 thao tác trên 353 frame: 198 xóa box sai hoặc trùng, 118 đổi lớp, 52 sửa ID và 31 chỉnh tọa độ. Đã đối chiếu toàn bộ 21.927 frame JSONL với nhật ký, 828.844 dòng MOT với ROI JSONL và YOLO ở từng frame có sửa.

- HUCE_003: từ nhiều mảnh box thành đúng một box bus ID 27 trong từng frame 1545–1570. [Ảnh kiểm tra trang 1](corrected_geometry_1.jpg), [trang 2](corrected_geometry_2.jpg), [trang 3](corrected_geometry_3.jpg).
- NEU_002: chỉnh năm cạnh dưới của box xe ba bánh để bao bánh trước. [Ảnh có thước tọa độ](tricycle_geometry.jpg).
- HUST_001 và NEU_001: xóa nhiều box lặp lại trên biển và cổng, đồng thời bỏ box phụ trên xe buýt đã có box chính. [Toàn cảnh HUST](context_hust_001.jpg), [toàn cảnh NEU](context_neu_001.jpg).
- HUCE_002: sửa lớp của van trung chuyển Hà Sơn và các van chở khách có dãy kính hông. [Ảnh đối chiếu](context_huce_002.jpg).

Đợt tiếp theo đang rà biên box trên các xe buýt đêm NEU_001 ID 21, 69 và 141, gồm [78 box đã lập chỉ mục](next_neu_bus_geometry.csv). Hai đề xuất nối ID cần xử lý cùng box ngoài ROI được lưu tại [deferred_id_links.json](deferred_id_links.json). Một số phương tiện sát mép hoặc chưa phân biệt được van chở khách và van hàng vẫn cần đối chiếu thêm.

## Đợt hai và kiểm tra box trùng

Bản `data/final_v268_truck_bus_reviewed_02` xử lý 124 thao tác trên 102 frame sau khi xem lại 78 box xe buýt đêm và 33 frame có khoảng đứt track ngắn. Gồm 72 chỉnh tọa độ, 19 box bổ sung, 10 đổi lớp, 9 gán ID và 14 xóa. Bản này có 860 box truck và 957 box bus trong ROI.

- [Kế hoạch sửa](refinement_plan.json), [ảnh đo các khoảng đứt track](short_gap_calibrated.jpg), [ảnh kiểm tra tọa độ trang 1](refinement_overlay_1.jpg), [trang 2](refinement_overlay_2.jpg), [trang 3](refinement_overlay_3.jpg), [trang 4](refinement_overlay_4.jpg) và [trang 5](refinement_overlay_5.jpg).
- Bốn khoảng trống của bus ID 183 ở NEU_001 có box đầy đủ trong bản full nhưng tâm nằm ngoài ROI. Không thêm box ROI cho các frame đó.
- Sau khi mở ảnh đối chiếu của 87 cặp chồng nhau, chọn 34 box dư để xóa vì cùng xe đã có box đúng lớp và ID. [Danh sách sửa](overlap_confirmed_plan.json) · [Trang ảnh 1](remaining_overlap_1.jpg), [trang 2](remaining_overlap_2.jpg), [trang 3](remaining_overlap_3.jpg) và [trang 4](remaining_overlap_4.jpg).
- Đã đo thêm 12 box bus ở VUTM_001 ID 27 và 51 có biên dưới cắt bánh hoặc cản xe. [Ảnh đo trang 1](geometry_followup_vutm_001_1.jpg), [trang 2](geometry_followup_vutm_001_2.jpg) · [Kế hoạch đợt tiếp theo](next_vutm_geometry_plan.json).

Bản sau bước bỏ box trùng là `data/final_v268_truck_bus_reviewed_03`. Đã kiểm tra nhật ký 34 thao tác xóa trên 33 frame và đối chiếu đầy đủ full JSONL, MOT cùng YOLO ở các frame sửa. ROI hiện có **855 box truck** và **957 box bus**. Danh sách 12 box VUTM đã được kiểm tra chỉ số trên bản này, chưa áp dụng.

## Đợt bốn và năm

Bản `data/final_v268_truck_bus_reviewed_04` sửa 424 lớp ngoài ROI trên tám track để khớp với cùng xe trong ROI, đồng thời chỉnh 12 mép dưới ở VUTM_001. [Danh sách sửa](geometry_and_track_classes_plan.json).

Bản `data/final_v268_truck_bus_reviewed_05` đo lại và chỉnh 20 mép dưới của bus ID 27 và 51 ở VUTM_001. Đường đỏ là mép cũ và đường xanh là mép mới. ROI vẫn có **855 box truck** và **957 box bus**. [Ảnh đối chiếu](vutm_lower_edge_final.jpg) · [Danh sách sửa](vutm_lower_edge_plan.json).

[Danh sách cần rà thêm](needs_review_roi.jsonl) xác định chính xác 147 box trong ROI theo video, frame và chỉ số dòng. Gồm 63 box của track 460 ở NEU_001, 67 box của track 2504 và 2600 ở VUTM_002, cùng 17 box vật thể sát mép trái HUST_003. Các box này vẫn giữ lớp hiện tại trong nhãn xuất.

## Đợt sáu và bảy

Bản `data/final_v268_truck_bus_reviewed_06` bỏ tám box trùng trên sáu frame HUST_003. Mỗi box bỏ có bốn cạnh lệch tối đa một pixel so với box giữ lại. Lớp của vật thể sát mép trái vẫn cần xác minh. [Danh sách sửa](hust_left_duplicate_plan.json) · [16 dòng cần rà sau chỉnh sửa](needs_review_roi_after_hust.jsonl).

Đối chiếu ảnh thân xe cho thấy ID 460 và 2600 có vách kín ở khoang sau, và ID 2504 có phần mui thùng tách khỏi cabin. Giữ lớp truck cho ba track này. [ID 460](vehicle_body_460.jpg) · [ID 2600](vehicle_body_2600.jpg) · [ID 2504](vehicle_body_2504.jpg).

Bản `data/final_v268_truck_bus_reviewed_07` bỏ thêm 10 box trùng sau khi đối chiếu các frame lân cận của SUV và van chở khách. [Danh sách sửa](overlap_track_confirmed_plan.json) · [Trang ảnh 1](overlap_track_context_1.jpg) · [Trang ảnh 2](overlap_track_context_2.jpg).

Đã kiểm tra đầy đủ bản 07 gồm **842 box truck** và **952 box bus** trong ROI. [Danh sách 28 dòng cần rà](needs_review_roi_after_07.jsonl) gồm các vật thể sát mép trái HUST_003 và hai ID chồng nhau của một xe bị ngược sáng ở VUTM_002.

Đã xác nhận ID 1874 ở VUTM_002 là pickup có thùng hở. Bản 08 đã giữ một ID trên toàn track, sửa 136 lớp, nối một frame bị tách ID và bỏ một box trùng. Bản này có 866 box truck và 952 box bus trong ROI. [Ảnh đối chiếu](vutm_pickup_identity_1874.jpg) · [Danh sách sửa](vutm_open_bed_identity_plan.json).

Bản 09 đã chỉnh bảy cạnh box bị cắt thân xe trong NEU_001 và NEU_003. Số box ROI vẫn là 866 truck và 952 bus. [Ảnh đối chiếu](adjacent_geometry_overlay.jpg) · [Danh sách sửa](adjacent_geometry_confirmed_plan.json).


Quét dọc theo đoạn camera lia ở HUST_003 cho thấy vật thể ở mép trái cuối video là xe điện chở khách đang đỗ. Bản 10 xử lý các box truck/bus trên vật thể này và các box bám nhầm vào kết cấu trắng phía trái ở đoạn trước. Bản đã kiểm tra có 851 box truck và 948 box bus trong ROI. [Chuỗi ảnh](hust_left_golf_cart_context.jpg) · [Danh sách sửa](hust_pan_identity_plan.json).

Đã đối chiếu video HDR gốc cho cặp ID 2408/460 ở VUTM_002. Ánh sáng vẫn che chi tiết cần để phân biệt xe chở khách và xe hàng. [Ảnh HDR](vutm_2408_hdr_source.jpg) · [12 dòng còn cần rà](needs_review_roi_after_10.jsonl)


## Đợt 11 đến 13

Bản 11 nối một frame của xe bị ngược sáng VUTM_002 về ID 2408 và bỏ dự đoán trùng ở frame 2052. Lớp car được giữ tạm theo track chính. [Danh sách sửa](backlit_identity_plan.json) · [11 box cần xác minh lớp](needs_review_roi_after_11.jsonl).

Bản 12 xác nhận xe ba bánh ID 824 ở NEU_001 có thùng hàng và van ID 1478 ở VUTM_002 có vách khoang hàng kín. Sửa lớp cho hai track và bỏ sáu box trùng. [Ảnh xe ba bánh](near_exact_track_824.jpg) · [Ảnh van từ video HDR](vutm_1478_hdr_body.jpg) · [Danh sách sửa](near_exact_confirmed_plan.json).

Bản 13 xử lý các dự đoán truck ở mép ảnh bám vào SUV hồng của HUCE_002 và xe máy trắng của VUTM_002. [Chuỗi SUV](border_pair_huce_timeline.jpg) · [Chuỗi xe máy](border_vutm_scooter_detail.jpg) · [Danh sách sửa](border_suv_scooter_plan.json).

## Đợt 14 đến 16

- Bản 14 sửa các box truck chồng lên SUV tại HUCE_002 và van chở khách tại NEU_001, VUTM_001. [Danh sách sửa](remaining_high_overlap_plan.json).
- Bản 15 đo lại năm box cuối của bus ID 27 ở VUTM_001, nối hai box cuối về đúng lớp và ID, và sửa lớp của một xe con đỗ sau hàng rào tại NEU_001. [Ảnh mép box](vutm_bus_exit_reviewed.jpg) · [Danh sách sửa](vutm_bus_exit_plan.json).
- Bản 16 nối ba box bus và hai box van chở khách của VUTM_002 về đúng track khi xe rời mép phải. [Chuỗi ảnh](remaining_border_class_timeline.jpg) · [Danh sách sửa](vutm_002_vehicle_exit_plan.json).


## Đợt 17

Tách hai van chở khách chạy ngược chiều ở HUST_003 và khôi phục ID 262, 147. Các frame 1792–1794 có box đã tách với tâm ngoài ROI nên lưu trong nhãn toàn khung hình. Đợt này cũng sửa các dự đoán truck sát mép ảnh HUCE_002 và HUCE_003. [Ảnh sau chỉnh](hust_crossing_vans_corrected.jpg) · [Danh sách sửa](border_overlap_followup_plan.json).

## Đợt 18

Đo lại 20 box của xe tải Đức Long ID 34, đoạn 729–749 ở NEU_003. Chỉnh mép trên để bao phần thùng còn thấy và nới mép phải ở những frame cắt gương. [Ảnh đối chiếu 729–740](neu_003_cargo_top_edge_reviewed.jpg) · [Ảnh gốc 741–760](neu_003_cargo_top_edge_followup.jpg) · [Danh sách sửa](neu_003_cargo_top_edge_plan.json).

Bản 18 đã kiểm tra và có **851 box truck, 953 box bus** trong ROI. Bản 19 đang xuất bốn thay đổi mép cabin và thùng HUCE_003 ID 58. [Ảnh chỉnh mép](huce_003_cargo_58_front_reviewed.jpg).

## Đợt 19 đến 21

- Bản 19 chỉnh bốn box đầu cabin xe tải ID 58 ở HUCE_003. Bản 20 chỉnh thêm cạnh dưới ở frame 1232 và khôi phục năm frame đầu/cuối bị thiếu nhãn truck hoặc sai lớp. [Chuỗi vào khung](huce_003_cargo_58_entry_coverage.jpg) · [Chuỗi ra khung](huce_003_cargo_58_exit_coverage.jpg) · [Ảnh box đo lại](huce_003_cargo_58_coverage_measured.jpg).
- Bản 21 nối đoạn xe ba bánh chở hàng ở NEU_001 về một ID 418 qua khúc rẽ. [Quỹ đạo qua các frame](neu_001_cargo_trike_trajectory.jpg) · [Ảnh box đo lại](neu_001_trike_gap_measured.jpg) · [Danh sách sửa](neu_001_cargo_trike_bridge_plan.json).

Bản 20 đã đối chiếu toàn bộ JSONL và MOT, cùng YOLO của bảy frame chỉnh sửa. Tổng ROI là **855 box truck** và **953 box bus**. Bốn box vẽ bổ sung sẽ được chuẩn hóa trường `conf` và nguồn nhãn ở bản 21.

## Đợt 22 và 23

Bản 22 nối nốt phần đầu của xe ba bánh ID 418, gồm 25 frame từng thiếu box hoặc có nhãn gán nhầm vào bánh trước. Bản đã đối chiếu có 919 box truck và 953 box bus trong ROI. [Ảnh box](neu_001_trike_early_gap_measured.jpg) · [Danh sách sửa](neu_001_cargo_trike_early_gap_plan.json).

Bản 23 chỉnh box cho bus ID 183 ở NEU_001, gồm các frame bị tách thành box đầu và đuôi của cùng xe. Đồng thời chỉnh mép trên của thùng xe tải ID 34 ở NEU_003. Tâm của box đã chỉnh quyết định có nằm trong ROI hay không. [Ảnh bus](neu_roi_gaps_after_1.jpg) · [Ảnh tiếp theo](neu_roi_gaps_after_2.jpg) · [Ảnh xe tải](neu_roi_gaps_after_3.jpg) · [Danh sách sửa](neu_bus_truck_roi_gaps_plan.json).

Bản 23 đã kiểm tra và có **915 box truck, 956 box bus** trong ROI. Bản 24 đang xuất 20 chỉnh sửa mép mái, mép khung hình và cản sau trên các frame liền kề của bus ID 183. [Ảnh đo](neu_bus183_outer_measured_source.jpg) · [Danh sách sửa](neu_bus183_outer_plan.json).

## Đợt 24 và 25

[Ảnh chồng box sau chỉnh của bản 24](neu_bus183_outer_reviewed.jpg) bao gồm 20 box mái, mép hình và cản sau của bus ID 183.

Bản 25 chuẩn hóa lớp và ID của các box đã có trong 48 frame cuối có dự đoán của bus ID 183. Toàn bộ các box này ở ngoài ROI. [Chuỗi nhận dạng](neu_bus183_tail_identity.jpg) · [Danh sách sửa](neu_bus183_full_tail_plan.json).

Bản bàn giao là [`data/final_v268_truck_bus_reviewed_25`](../../data/final_v268_truck_bus_reviewed_25/README.md), gồm **915 box truck** và **954 box bus** trong ROI của 11 video. Danh sách 11 box của xe ngược sáng VUTM_002 ID 2408 được lưu kèm trong [bản xuất](../../data/final_v268_truck_bus_reviewed_25/needs_review_roi.jsonl).
