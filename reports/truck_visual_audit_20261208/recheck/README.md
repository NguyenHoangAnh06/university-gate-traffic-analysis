# Kiểm tra lại nhãn truck sau phát hành

Bản kiểm tra: `data/final_v268_truck_reviewed`. Đếm trực tiếp trên JSONL theo lớp truck. ROI có 959 box trên 851 frame, gồm 743 box có ID (khớp số dòng truck trong MOT), 216 box không ID và 25 cặp video/ID. Full JSONL, gồm cả ngoài ROI, có 4.884 box trên 3.980 frame và 59 cặp video/ID.

Đã xem đủ 216 ảnh cắt của các box không ID và 69 ảnh cắt lấy đầu, giữa, cuối của 25 ID. Các lỗi rõ ràng còn lại:

| Video | Frame | Box pixel xyxy | Vật thể |
|---|---|---|---|
| HUST_001 | 1747 | 0.2, 569, 71.5, 649 | Bảng trắng cố định |
| NEU_001 | 1356 | 1021.5, 593, 1122, 741 | Biển quảng cáo |
| NEU_001 | 1357 | 1021.5, 594, 1122, 744 | Biển quảng cáo |
| NEU_001 | 1358 | 1022, 594, 1124, 743 | Biển quảng cáo |
| NEU_001 | 1658 | 1078, 592, 1182, 747 | Biển quảng cáo |
| VUTM_001 | 1711 | 1220, 946, 1344, 1078 | Thùng rác |

HUCE_002 ID 100 và 136 có vẻ bám cùng một van đỏ. Cần xem chuỗi gốc và xác nhận công năng của van. Ảnh cắt của một số box sát mép cũng chưa đủ để quyết định lớp. Không thể suy ra số lượt xe duy nhất hoặc tổng số xe bị bỏ sót từ kiểm tra này. Không thay đổi bản nhãn trong lần kiểm tra lại.
