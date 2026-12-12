# C1 · So độ phân giải train 640 và 960

Cả hai nhánh train thêm 3 epoch từ cùng checkpoint B1, dùng cùng dữ liệu BDD, batch 2 và seed 42. Kết quả dưới đây đều chấm ở inference 960.

| Chỉ số | Train 640 | Train 960 |
|---|---:|---:|
| mAP50–95 tổng | 31,50% | 33,64% |
| AP50–95 người | 28,60% | 30,06% |
| AP50–95 xe máy | 8,86% | 10,25% |
| AP50–95 xe tải | 37,28% | 41,58% |
| Chênh mAP50–95 sáng so với A0 | −4,27 đpt | −2,12 đpt |
| Tăng recall người nhỏ tối tại precision A0 | +7,31 đpt | +3,22 đpt |
| Tăng recall xe máy nhỏ tối tại precision A0 | −3,45 đpt | +3,45 đpt |

Train 960 hơn train 640 khoảng 2,14 điểm mAP50–95 nhưng vẫn dưới B1 trước khi train tiếp (34,02%). Cả hai không qua cổng BDD. Ở train 960, recall của hai lớp nhỏ tăng dưới 5 điểm và AP sáng giảm hơn 2 điểm so với A0. Kết quả là một lượt thăm dò trên BDD. C1 chính thức vẫn cần checkpoint phù hợp từ nhánh dữ liệu đạt tiêu chí.

[Chấm train 640](eval_640_960.json) · [Chấm train 960](eval_960_960.json) · [Cổng BDD 640](screen/train_640.json) · [Cổng BDD 960](screen/train_960.json)
