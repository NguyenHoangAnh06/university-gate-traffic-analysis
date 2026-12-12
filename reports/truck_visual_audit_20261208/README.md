# Kiểm tra trực quan nhãn truck trong final_v268

## Phạm vi

Kiểm tra trên ảnh gốc 10 FPS và bbox từ `labels/roi` của bản V268. Phân loại theo hướng dẫn dự án: xe có thùng hàng, pickup lộ rõ thùng hàng và panel van có thân chở hàng nhận dạng được thuộc truck. Van chở khách thuộc car, xe buýt và coach lớn thuộc bus. Các khung mẫu được chọn để tìm và xác minh lỗi, nên tỷ lệ lỗi trong mẫu không thể dùng làm tỷ lệ lỗi của toàn bộ dữ liệu.

## VUTM

Đã xem 47 crop ở VUTM_001 (11 ID và 14 mẫu không ID, trên 402 box truck) và 40 crop ở VUTM_002 (9 ID và 17 mẫu không ID, trên 173 box truck). Với mỗi ID chọn đầu, giữa và cuối khi có đủ frame. Mẫu không ID lấy cách đều theo thứ tự xuất hiện.

| Video | Frame hoặc track ID | Kết quả |
|---|---|---|
| VUTM_001 | Không ID, frame 14, 710, 975, 985, 1001, 1390, 1411, 1431, 1538, 1590, 1742, 2198 | Thùng rác lặp lại, gắn nhầm truck. |
| VUTM_001 | ID 196 / frame 735–767, ID 568 / 1673–1711, ID 604 / 1791–1819 | Van thân có dãy kính khoang khách, đề xuất car theo guideline; xem frame 751, 1692, 1805. |
| VUTM_001 | ID 2282 → 400, frame 1387 → 1388 | Cùng van hàng trắng có chữ bên hông, đổi ID giữa hai frame liên tiếp. |
| VUTM_001 | ID 178 tại 607, ID 2606 tại 1532, ID 232 tại 869 | Pickup lộ thùng và xe tải mui bạt làm mẫu đúng lớp. |
| VUTM_002 | Không ID, frame 64, 66, 69, 116, 215, 219 | Thùng rác lặp lại, gắn nhầm truck. |
| VUTM_002 | Không ID, frame 42, 68 | SUV có nóc kín, gắn nhầm truck. Frame 1922 có hình dáng MPV nhưng bị che/cắt, cần xem chuỗi trước khi sửa. |
| VUTM_002 | ID 1514 → 214, frame 1340 → 1341 | Cùng van hàng trắng, đổi ID giữa hai frame liên tiếp. |
| VUTM_002 | ID 478 tại 2306, ID 490 tại 2339 | Panel van thân kín, phù hợp truck. |

Ảnh đối chiếu: [VUTM_001 trang 1](vutm_001_01.jpg), [trang 2](vutm_001_02.jpg), [VUTM_002 trang 1](vutm_002_01.jpg), [trang 2](vutm_002_02.jpg).

Chuỗi liền frame cho thấy pickup đen ở VUTM_001 chuyển từ `car` ID 698 (605) sang `truck` không ID (606), rồi `truck` ID 178 (607). Van hàng trắng ở 1358–1359 đã nhìn thấy ngay trước khi có box ID 2282 ở 1360. Xe xanh VUTM_002 cũng xuất hiện trước box truck ID 2600 ở 2384; cần xác nhận loại van và vị trí tâm theo ROI trước khi bổ sung. Đây là các điểm cần soát khi đo bỏ sót. [Chuỗi đối chiếu](vutm_class_transition.jpg), [VUTM_001 toàn cảnh](vutm_001_context.jpg), [VUTM_002 toàn cảnh](vutm_002_context.jpg).

## HUST

Đã xem 18 frame mẫu. Toàn bộ ROI có 158/14/53 box truck lần lượt ở HUST_001/002/003, trong đó 158/14/29 box không có ID. Các box giữa cảnh trong mẫu thường khớp xe thật; một số box rộng khi xe khuất sau cây. HUST_002 frame 70 và HUST_003 frame 463, 1820 chỉ thấy lát nhỏ của vật ở mép trái, khó xác nhận lớp. HUST_003 ID 106 (1195–1217) bám một xe trắng, box thu hẹp khi xe ra khỏi khung. ID 346 tại frame 1798 là xe trắng nhỏ, chưa đủ chi tiết để chốt truck hay van chở khách. [HUST_001](hust_001_trucks.jpg), [HUST_002](hust_002_trucks.jpg), [HUST_003](hust_003_trucks.jpg), [HUST_003 crop gốc](hust003_native.jpg).

## NEU

Agent xem 16 crop truck và 37 frame toàn cảnh mỗi video, cách 50 frame với ảnh toàn cảnh. Tổng box truck trong ROI lần lượt là 260/96/145, trong đó 170/23/30 box không có ID.

| Video | Frame hoặc ID | Kết quả |
|---|---|---|
| NEU_001 | 523, 570 | Biển quảng cáo ven đường bị gắn nhầm truck. |
| NEU_002 | 3, 236, 1364 | Biển quảng cáo ven đường bị gắn nhầm truck. |
| NEU_002 | ID 2546, 1214–1226 | Xe tải chở hàng có vẻ đúng lớp. Box theo xe, hơi rộng. |
| NEU_003 | 131, 407 | Biển quảng cáo ven đường bị gắn nhầm truck. |
| NEU_003 | 622, 641, 762, 764 | Nghi gắn truck cho xe chở khách/SUV. Hai box truck chồng lên cùng xe tại 762/764, gồm ID 34 và một box không ID. |

Ảnh crop: [NEU_001](neu/neu_001_truck_crops.jpg), [NEU_002](neu/neu_002_truck_crops.jpg), [NEU_003](neu/neu_003_truck_crops.jpg).

## Kiểm kê nhãn trong ROI

| Video | Frame | Box truck | Box truck không ID | ID truck khác nhau |
|---|---:|---:|---:|---:|
| HUCE_001 | 1822 | 19 | 19 | 0 |
| HUCE_002 | 1807 | 282 | 101 | 7 |
| HUCE_003 | 1804 | 105 | 50 | 4 |
| HUST_001 | 1828 | 158 | 158 | 0 |
| HUST_002 | 1872 | 14 | 14 | 0 |
| HUST_003 | 1853 | 53 | 29 | 2 |
| NEU_001 | 1809 | 260 | 170 | 5 |
| NEU_002 | 1807 | 96 | 23 | 2 |
| NEU_003 | 1809 | 145 | 30 | 2 |
| VUTM_001 | 3005 | 402 | 92 | 11 |
| VUTM_002 | 2511 | 173 | 34 | 9 |
| **Tổng** | **21927** | **1707** | **720** | **42** |

Số ID được tính riêng trong từng video. Các số trong bảng là kết quả đếm toàn bộ JSONL, còn kết luận trực quan lấy từ các frame và crop đã xem.

## HUCE

Tổng số frame có ít nhất một box truck lần lượt là 19, 147 và 68. Ở HUCE_001, frame 1366 cho thấy xe buýt xanh trắng bị gắn truck. Ở HUCE_002, chuỗi ID 10/76 bám van có cửa kính khoang khách, cần rà lại lớp car theo guideline. Ở HUCE_003, frame 116 box truck nằm trên vùng tường/vật thể khuất và frame 431 box nằm ở phần thùng giao hàng của xe máy sát mép ảnh. [HUCE_001 frame 1366](huce_001_sheet_03.jpg), [HUCE_003 frame 116 và 431](huce_003_sheet_01.jpg).

Agent xem 80 frame HUCE, gồm 57 frame có box truck và 23 frame không có box truck. Chi tiết:

| Video | Frame hoặc track ID | Kết quả |
|---|---|---|
| HUCE_001 | 187–191, 931–935, 1366–1437 | Các mẫu bám ba lượt xe buýt/minibus, sai hoặc nghi sai lớp. Các box đều thiếu ID. |
| HUCE_002 | ID 10, 0–96, và các đoạn 334–358, 1490–1514 | Van có kính khoang khách, cần rà lớp. Box cuối một số đoạn bị cắt ở mép ảnh. |
| HUCE_002 | 1565, 1568 | Box truck trên SUV đỏ và vùng ô che. |
| HUCE_003 | ID 58, 1229–1260, ID 82 tại 1247 | Xe tải nhỏ mui bạt là mẫu đúng lớp. Hai box chồng nhau tại 1247, nghi trùng ID, cần xem chuỗi. |
| HUCE_003 | 1557–1570 | Xe buýt/coach gắn nhầm truck. Tại 1557, box quá cao và rộng so với phần thân xe nhìn thấy. |

Trong 23 frame HUCE không có box truck, agent chưa thấy xe tải chở hàng bị bỏ sót đủ rõ để xác nhận.

## Ảnh hưởng đến benchmark

Các nhãn truck sai có thể biến dự đoán đúng lớp thành lỗi khi đối chiếu với V268. Các ID tách và box không ID ảnh hưởng trực tiếp tới đánh giá tracking. Kiểm tra theo mẫu đã xác nhận có lỗi lặp lại, nhưng chưa đủ để ước lượng precision/recall của chính bộ nhãn. Bản audit chỉ đọc dữ liệu và không sửa nhãn.


## Bản phát hành sau khi sửa

Bản `data/final_v268_truck_reviewed` áp dụng các chỉnh sửa trong bốn file `*_fixes.json`. Các dòng ở trên ghi lại nhận định trong lần lấy mẫu đầu tiên. Khi ảnh cắt dày hơn làm rõ đối tượng, danh sách chỉnh sửa được cập nhật theo ảnh mới. Ví dụ, HUST_001 có cụm biển báo cố định từng khó thấy trên ảnh toàn cảnh, còn NEU_003 frame 762–764 có box trùng của xe tải Đức Long ID 34. Bản phát hành ghi từng thao tác cùng giá trị trước và sau tại `label_changes.jsonl`. Các trường hợp bị che khuất hoặc chưa rõ lớp được giữ lại khi ảnh chưa đủ căn cứ.
