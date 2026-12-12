# Dataset audit — 13 video test ngoài miền

> Metadata do script thu thập. Nhận xét hình ảnh là rà soát ban đầu từ 12 frame lấy đều trên mỗi video; cần xem clip liên tục trước khi khóa Gold segments và FPS benchmark.

## Tóm tắt inventory

- Video tìm thấy: **13/13**.
- Tổng dung lượng: **2.987 GB** (thập phân).
- Tổng thời lượng theo metadata: **44.44 phút**.
- Video có HDR metadata: **11**.
- Video có VFR theo kiểm tra PTS packet: **9**; `unknown`: **0**.
- Frame map được lập từ presentation timestamps của video packets; frame index chuẩn giữ nguyên thứ tự hiển thị sau xử lý rotation.

## Theo địa điểm

| Site | Video | Thời lượng (phút) | Codec | Kích thước | FPS avg | HDR | VFR |
|---|---:|---:|---|---|---:|---:|---:|
| `hust` | 3 | 9.25 | hevc | 1920×1080 | 29.973829, 29.97383, 29.977837 | 3 | 3 |
| `neu` | 3 | 9.04 | hevc | 1920×1080 | 29.973993, 29.974022 | 3 | 3 |
| `huce` | 3 | 9.05 | hevc | 1920×1080 | 29.973941, 29.973993, 29.978038 | 3 | 3 |
| `vutm` | 2 | 9.19 | hevc | 1920×1080 | 29.995619, 29.995674 | 2 | 0 |
| `ptit` | 2 | 7.90 | h264 | 480×854 | 30.0 | 0 | 0 |

## Quan sát hình ảnh ban đầu

| Video | Camera | Ánh sáng | Mật độ | Ghi chú |
|---|---|---|---|---|
| `hust_001` | fixed | night | medium | HDR metadata present; Camera framing appears stable; headlight glare and low light; motorcycles and pedestrians are visible; verify small/distant objects. |
| `hust_002` | fixed | day | low | HDR metadata present; Stable wide view; sparse traffic; tree and gate structures occlude portions of the scene. |
| `hust_003` | fixed | day | medium | HDR metadata present; Stable view; motorcycles and pedestrians with some cars; foreground wall/tree partially occludes the road. |
| `neu_001` | fixed | night | high | HDR metadata present; Dense mixed traffic; strong headlight glare and bright sign lighting; bus and cars are visible among motorcycles. |
| `neu_002` | fixed | day | high | HDR metadata present; Dense intersection with many motorcycles, pedestrians, and cars; several small or overlapping objects. |
| `neu_003` | fixed | day | high | HDR metadata present; Dense mixed traffic with motorcycles, pedestrians, cars, and larger vehicles; overlap and occlusion are common. |
| `huce_001` | fixed | night | medium | HDR metadata present; Stable night view; headlight glare; cars, motorcycles, pedestrians, and a bus are visible. |
| `huce_002` | fixed | day | high | HDR metadata present; Busy crossing with motorcycles, cars, and pedestrians; foreground pedestrians and vehicles create frequent overlap. |
| `huce_003` | fixed | day | medium | HDR metadata present; Stable daytime view with cars, motorcycles, and pedestrians; moderate traffic and partial occlusion near the frame edges. |
| `vutm_001` | fixed | day | medium | HDR metadata present; Elevated wide intersection view; motorcycles and cars move through several directions; distant objects are small. |
| `vutm_002` | fixed | day | medium | HDR metadata present; Elevated intersection view; motorcycles, cars, and pedestrians; some overlap near the curb and frame edges. |
| `ptit_001` | fixed | day | low | Portrait 480x854 view from the sidewalk; sparse visible traffic and many vehicles are distant; contact samples show no clear framing drift. |
| `ptit_002` | fixed | day | low | Portrait 480x854 view from the sidewalk; sparse traffic and small distant vehicles; contact samples show no clear framing drift. |

## Cần kiểm tra tiếp trước khi khóa benchmark

- Xem các preview liên tục để xác nhận độ ổn định camera, rung, đổi hướng, ánh sáng, thời tiết và motion blur.
- Rà các lớp thực sự có mặt, xe nhỏ/xa, che khuất, đối tượng ngoài taxonomy và các đoạn phù hợp làm Gold.
- 11 file `.MOV` mang metadata HDR HLG/Dolby Vision; kiểm tra pipeline decode/hiển thị CVAT trước khi tạo canonical video.
- Hai file PTIT chỉ 480×854, portrait và có nhiều xe nhỏ ở xa; tính khả năng nhận diện được đối tượng trước khi đưa vào Gold Detection/MOT.

Contact sheets nằm trong `reports/contact_sheets/`; clip xem nhanh 15 giây nằm trong `reports/previews/`. Visual assets của nguồn HDR được tone-map sang BT.709 để xem, không ghi đè hay chuyển đổi video gốc. Các nhận xét trên là tóm tắt khảo sát ban đầu, không phải GT.
