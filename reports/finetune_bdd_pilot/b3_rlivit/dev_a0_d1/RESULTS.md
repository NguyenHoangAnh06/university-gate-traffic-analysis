# Đối chứng A0 và D1 trên camera R-LiViT giữ riêng

Chấm 144 frame sáng và 228 frame tối từ vị trí 1. Cả hai dùng cùng checkpoint YOLO26m, inference 960 và cùng nhãn RGB. D1 bổ sung crop vùng đường xa cho người và xe máy.

| Chỉ số | A0 | D1 |
|---|---:|---:|
| mAP50–95 sáng | 38,79% | 38,67% |
| mAP50–95 tối | 22,25% | 22,12% |
| Recall người nhỏ tối tại precision ít nhất 98,10% | 17,57% (107/609) | 15,76% (96/609) |
| Recall xe máy nhỏ tối tại precision ít nhất 33,33% | 3,13% (1/32) | 3,13% (1/32) |

Trên camera này, D1 chưa đạt mức tăng 5 điểm phần trăm recall ở cả hai lớp nhỏ. Điểm xe máy dựa trên 32 box theo frame, có thể lặp cùng đối tượng trong một sequence. Precision tham chiếu 33,33% dựa trên 6 dự đoán A0. Những con số này đo hiệu quả chuyển sang một camera mới và cần đọc cùng kết quả CampusFlow.

[Số liệu và ngưỡng](comparison.json) · [Phân chia theo vị trí](../split_lock.json)
