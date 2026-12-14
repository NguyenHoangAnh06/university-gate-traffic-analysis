# Rà độc lập sau bản sửa truck

Bản được xem: `data/final_v268_truck_box_checked`. Đã tự mở và xem đủ 20 bảng ảnh cắt đại diện từng box còn lại trong ROI, sau đó xem ảnh rộng ở 48 vị trí trọng điểm. Số trên ảnh khớp với cột box của CSV. Cột index là vị trí detection trong JSONL, đếm từ 0.

| Kết quả xem ảnh | Số box |
|---|---:|
| Không thấy lỗi rõ | 579 |
| Xác nhận vẫn cần chỉnh | 46 |
| Chưa đủ bằng chứng | 240 |
| Tổng | 865 |

- **32 lỗi tọa độ.** HUCE_002 frame 335 cắt đầu van. HUCE_003 frame 1236–1242 cắt cabin hoặc phần trước của xe tải xanh, còn frame 1251–1253 có biên phải lấn ra sau đuôi xe. NEU_003 frame 752–772 có box ôm cabin nhưng bỏ phần thùng xe Đức Long còn nhìn thấy. [Ảnh HUCE_003](lorry_extent.jpg) · [Ảnh NEU_003](neu_extent.jpg).
- **14 lỗi ID.** Có 13 box không ID trên cùng một xe ba bánh chở hàng có mui ở NEU_002, trong đoạn frame 1213–1226. Van trắng ID 2546 là xe khác. VUTM_002 frame 1689 bám cùng chiếc xe được gắn ID 334 ở frame 1690 nhưng chưa có ID. [Ảnh phương tiện và ID](class_and_id.jpg).
- **Các lớp chưa chốt.** Van đỏ HUCE_002 ID 100 có cửa kính hông và chữ XE TRUNG CHUYEN. Van NEU_001 ID 460 bị lóa đèn. VUTM_002 ID 2504 và 2600 cần góc nhìn rõ hơn về phần thân sau hoặc khoang hàng. Các box còn lại trong nhóm chưa kết luận chủ yếu quá hẹp ở mép ảnh hoặc bị che.

[Đủ 865 kết quả theo box](review_results.csv) · [Các box cần sửa hoặc xác minh](review_exceptions.csv). Lần rà này không sửa nhãn. Phạm vi là các box truck hiện có trong ROI, nên kết quả không đo số xe bị bỏ sót.
