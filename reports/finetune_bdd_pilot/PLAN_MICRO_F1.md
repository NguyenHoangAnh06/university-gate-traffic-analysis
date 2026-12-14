# Kế hoạch tối đa hóa micro F1 phát hiện trên CampusFlow

## Điểm xuất phát và ngân sách lỗi

Chốt D1 ở confidence 0,25, ghép đúng lớp một-một tại IoU 0,50, 11 clip ROI, 21.927 frame, reviewed25, năm lớp. Đơn vị là box trên từng frame. TP 649.380, FP 68.517, FN 496.578 cho micro F1 = 2TP/(2TP+FP+FN) = 69,68%. Các clip CampusFlow tiếp tục chỉ dùng để đánh giá. Bỏ qua xe đạp và hai clip PTIT như benchmark cũ.

| Lớp | FN nhỏ | FN vừa | FN lớn | Tổng FN | FP |
|---|---:|---:|---:|---:|---:|
| Người | 78.271 | 215.174 | 8.635 | 302.080 | 35.148 |
| Xe máy | 36.397 | 136.098 | 13.316 | 185.811 | 27.427 |
| Ô tô | 2.058 | 3.674 | 2.452 | 8.184 | 4.004 |
| Xe buýt | 2 | 7 | 40 | 49 | 355 |
| Xe tải | 6 | 198 | 250 | 454 | 1.583 |

Tổng hợp trực tiếp từ [metrics.csv](d1_far_crop_all11/metrics.csv). Người và xe máy cỡ vừa chiếm **351.272 FN, tức 70,74% toàn bộ FN**. Hai lớp ở mọi kích thước chiếm 98,25% FN. NEU_001 có 114.090 FN (23,0%), tiếp đến NEU_003 67.992 và HUCE_002 58.953. Các số đếm thể hiện tác động lên micro F1, có thể bao gồm cùng đối tượng ở nhiều frame. Mức độ che khuất và nguyên nhân của từng FN cần kiểm tra riêng.

A0 → D1 thêm ròng 106.989 TP với 15.668 FP. D1 tăng F1 trên cả 11 clip, mạnh hơn ở nhóm tối (+12,10 điểm so với +5,55 sáng), thông lượng giảm từ 11,74 xuống 5,97 FPS. B1/B2/B3 đều kém A0. B3 tại conf chung 0,25 cũng chỉ đạt 52,31%. C1/C2 chưa cho bằng chứng đảo ngược kết quả. D1 trên camera R-LiViT giữ riêng chưa tái lập mức tăng recall cho vật nhỏ tối. Xem [kết luận các nhánh](PLAN_RESULTS.md) và [audit D1](d1_far_crop_all11/RESULTS.md).

Lỗi gọi xe máy thành người (2.231) và chiều ngược lại (1.687) đáng soi, nhưng nhỏ hơn nhiều so với tổng FN. HUCE_001 có vật tĩnh được cả detector lẫn reviewed25 gọi là người. Giữ số đo theo reviewed25 và báo riêng kết quả người kiểm tra trên mẫu. Thống kê khoảng mất dấu và ngưỡng tối ưu trong báo cáo YOLO đời trước cần đo lại cho D1.

## Thứ tự thực nghiệm và điều kiện quyết định

1. **Khóa phép chấm và dev.** Lưu hash checkpoint, nhãn, ROI theo frame, quy tắc kích thước, bộ ghép và danh sách clip. Replay cache phải khớp chính xác ba số TP/FP/FN trên. Chuẩn bị dev ngoài 13 video, ưu tiên clip mới cùng kiểu cổng trường, đủ ngày/tối, người đi bộ, người ngồi xe, xe máy, mật độ và phối cảnh tương tự. Tách theo camera hoặc buổi quay, gán và kiểm duyệt toàn bộ đối tượng trong các đoạn đã chọn. Dùng R-LiViT/BDD hiện có để khởi động, ghi riêng sai khác miền và độ phủ lớp. Nếu thiếu dev tương đồng, chỉ kết luận thăm dò. Khóa một tập clip mới độc lập để xác nhận nếu cần kết luận cho triển khai.
2. **Đo trần của box hiện có trên dev trước khi chạy GPU thêm.** Tạo cache xếp hạng trên dev theo cấu hình của ranked/run_manifest.json (crop floor 0,001, merge IoU 0,45), kiểm tra floor nhánh toàn ảnh, số box bị cắt bởi max_det và thứ tự ghép. Với mỗi GT chưa ghép, phân nhóm loại trừ nhau: có box cùng lớp IoU ≥0,50 trước lọc nhưng mất do score/merge/cạnh tranh ghép; chỉ có box khác lớp IoU ≥0,50; box cùng lớp tốt nhất IoU 0,30–0,49; còn lại. Lưu cache trước merge nếu cache cuối thiếu thông tin. Lấy mẫu theo clip, cỡ và ngày/tối, soi ảnh cùng frame liền kề cho ít nhất 30 ví dụ mỗi nhóm có đủ mẫu, ghi nhãn nghi sai riêng. Xuất số lượng FN theo nguyên nhân và theo vị trí trong/ngoài dải crop.
3. **Tối ưu ngưỡng đúng mục tiêu.** Replay D1 trên dev, quét confidence chung rồi theo lớp tại các điểm score của cache. Giữ IoU chấm 0,50. Tối đa hóa F1 từ tổng TP/FP/FN. Với ghép độc lập theo lớp, có thể tìm tỷ lệ tối ưu bằng lặp: tại F hiện hành chọn ngưỡng mỗi lớp tối đa hóa 2TP − F·(2TP+FP+FN), cộng counts, cập nhật F đến khi ổn định. Khi merge phụ thuộc ngưỡng phải replay đúng thứ tự và chấm lại cấu hình cuối. So với D1 mặc định và D1 một ngưỡng. Chỉ tách ngưỡng crop/toàn ảnh nếu tăng trên các fold camera. Ngưỡng từ reviewed25 trước đây chỉ dùng đối chiếu lịch sử.
4. **Tập trung sinh proposal người và xe máy cỡ vừa.** Cùng ngưỡng xuất thấp, cùng dev, so lần lượt full-frame 960, full-frame 1280, D1, rồi D1 thêm một dải crop chồng lấn phủ phần ROI còn nhiều FN. Chọn dải bằng bản đồ FN chuẩn hóa trên dev, kiểm tra cạnh crop và quy đổi tọa độ ảnh gốc. Nếu lỗi localization chiếm ưu thế, so giữ box full-frame với giữ box crop tại vùng giao. Quét IoU merge cùng lớp 0,35/0,45/0,55/0,65, theo dõi người/xe sát nhau bị gộp và box trùng. Mỗi lần chỉ đổi một thành phần trước khi phối hợp hai thay đổi thắng. Ghi ΔTP, ΔFP, ΔFN, micro F1 và FPS.
5. **Chỉ thêm model hoặc thời gian khi có lỗi phù hợp.** Nếu model thứ hai (ưu tiên YOLOv8m đã có) tìm được nhiều GT mà D1 bỏ sót trên cùng dev, thử hợp proposal sau hiệu chỉnh score và khử trùng cùng lớp. Đo số TP mới sau merge. Nếu FN là các khoảng trống ngắn giữa hai detection chắc chắn, thử bổ sung box score thấp có hỗ trợ từ hai phía ở 10 FPS; thử khoảng 1–3 frame trước. Kiểm tra xe đi ngang, che khuất, đổi hướng, biên ROI và người đứng yên. Chấm detection từng frame; ID tốt tự thân không làm tăng điểm này.
6. **Fine-tune có điều kiện.** Nếu sau bước 4–5 phần lớn FN còn thiếu cả proposal, dùng dữ liệu train mới từ camera cổng trường/đường phố tương đồng, ưu tiên người và xe máy cỡ vừa, cả sáng lẫn tối; thêm mẫu âm đã xác nhận ở vật tĩnh và biên crop. Audit quy tắc nhãn người ngồi xe và xe bị che, giữ replay dữ liệu phổ thông để hạn chế mất kiến thức pretrained. So fine-tune nhẹ với checkpoint gốc bằng cùng pipeline inference. Chọn checkpoint trên dev micro F1, rồi mới kết hợp crop. Không dùng clip test, frame lân cận của chúng hay pseudo-label CampusFlow để huấn luyện.

## Chọn bản cuối

Trên dev báo kết quả ngoài fold theo camera, cộng counts rồi tính F1 một lần. Báo thêm từng lớp, clip, ngày/tối và chi phí; dùng bootstrap theo clip để thể hiện độ bất định nếu đủ clip. Ưu tiên F1 cao nhất tái lập trên dev; khi chênh lệch nằm trong nhiễu đo, chọn bản nhanh hơn. Tiêu chí cũ “+5 điểm recall vật nhỏ tối ở precision cố định” chỉ còn là thống kê phụ. Ở mốc D1, một nhóm box bổ sung thuần túy cần tỷ lệ đúng trên 34,84% để tăng micro F1 nếu các ghép cũ giữ nguyên. Sau merge phải tính lại toàn bộ.

Khóa cấu hình và ngưỡng trước khi chấm cả 11 clip một lượt cùng D1. Xuất counts, micro P/R/F1, ΔF1 từng clip, FN theo lớp/cỡ, FP trùng, thời gian và ảnh các lỗi còn lại. Nếu tăng chỉ xuất hiện trên dev thì giữ D1 là kết quả CampusFlow tốt nhất đã xác minh. Đích định lượng để tham khảo: nếu FP đứng yên, chuyển 50.000 FN thành TP sẽ đưa F1 lên khoảng 73,1%; đây là kịch bản số học, chưa phải kết quả chạy.
