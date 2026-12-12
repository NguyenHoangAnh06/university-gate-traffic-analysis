# C2 · Kết quả thử tăng mẫu bus và truck

Hai nhánh train tiếp từ cùng checkpoint B1, mỗi nhánh 3 epoch ở 640 với 4.096 lượt ảnh train. Nhánh tăng mẫu thay 204 lượt ảnh, giữ số lượt theo nhóm ánh sáng. Cả hai checkpoint được chấm ở 960 trên cùng 512 ảnh BDD và 133 ảnh camera cố định MIO-TCD. MIO-TCD dùng confidence 0,25 và IoU ghép 0,50.

| Chỉ số | Đối chứng | Tăng mẫu | Chênh lệch |
|---|---:|---:|---:|
| BDD mAP50–95 toàn bộ | 32,30% | 32,19% | −0,11 đpt |
| BDD AP50–95 xe buýt | 37,91% | 37,91% | 0,00 đpt |
| BDD AP50–95 xe tải | 39,66% | 38,65% | −1,00 đpt |
| BDD mAP50–95 ban ngày | 34,80% | 34,20% | −0,60 đpt |
| MIO-TCD F1 ô tô | 19,25% | 14,29% | −4,97 đpt |
| MIO-TCD F1 xe buýt | 0,00% | 0,00% | 0,00 đpt |
| MIO-TCD F1 xe tải | 22,40% | 18,57% | −3,83 đpt |

Ở MIO-TCD, số dự đoán xe tải đúng giảm 14 → 13 và box sai tăng 24 → 40. Số lần ô tô bị gọi nhầm là xe tải giữ ở 5. A0 đạt F1 xe tải 32,79% và F1 xe buýt 56,76% trên tập mẫu này.

Tại precision của A0 trên BDD tối, nhánh tăng mẫu nâng recall người nhỏ 8,48 điểm phần trăm và recall xe máy nhỏ giữ nguyên. AP ban ngày thấp hơn A0 3,45 điểm. Nhánh này không đạt hai điều kiện về xe máy và AP ban ngày. Kết quả một seed và ba epoch cho thấy sampler đã thử không cải thiện phát hiện xe tải, nên giữ A0/D1 làm các mốc đối chứng. C2 chính thức còn phụ thuộc dữ liệu và checkpoint đủ điều kiện.

[BDD đối chứng](eval_control_960.json) · [BDD tăng mẫu](eval_treatment_960.json) · [Kiểm tra ngưỡng BDD](screen_treatment_960.json) · [Camera cố định MIO-TCD](mio_tcd_comparison.json)
