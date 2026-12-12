"""Write the Vietnamese report from verified ablation results."""
import csv

from campusflow_m04_ablation import OUT, read_json


def integer(value):
    return format(int(value),",").replace(",",".")


def decimal(value, digits=2):
    return f"{value:.{digits}f}".replace(".",",")


def pct(value,digits=2):
    return f"{decimal(100*value,digits)}%"


def pp(value):
    return f"{decimal(100*value)} đpt"


def row_description(row):
    return f'{row["experiment"]} confidence {decimal(row["confidence"])} / NMS {decimal(row["nms_iou"])}'


def read_csv(path):
    with path.open(encoding="utf-8",newline="") as handle:
        return list(csv.DictReader(handle))


def detector_table(field, rows):
    lines=[f"| {field} | TP | FP | FN | Precision | Recall | Micro F1 | Macro F1 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f'| {decimal(row["threshold"])} | {integer(row["TP"])} | {integer(row["FP"])} | {integer(row["FN"])} | '
                     f'{pct(row["precision"])} | {pct(row["recall"])} | {pct(row["f1"])} | {pct(row["macro_f1"])} |')
    return lines+[""]


def write_report():
    a=read_json(OUT/"analysis.json")
    verification=read_json(OUT/"baseline_verification.json")
    b=a["baseline"]
    planned=a["selected"]
    h1=a["H1_selected"]["micro_f1"]
    h3={r["threshold"]:r for r in a["H3"]}
    breakdown=a["fp_groups"]
    lines=[
        "# Ablation M04 FCOS ResNet50-FPN trên CampusFlow V268","",
        f'Kết quả trên {len(a["videos"])} video, {integer(a["frames"])} khung hình, dùng checkpoint epoch 5 và nhãn tham chiếu bản nháp V268. '
        'Đánh giá 5 lớp pedestrian, motorcycle, car, bus, truck. Ánh xạ person → pedestrian gồm cả rider_candidate. '
        'Chỉ xét hộp có tâm trong ROI và ghép một-một cùng lớp theo điểm dự đoán giảm dần.',
        "",
        "## Xác minh baseline","",
        f'Confidence {decimal(b["confidence"])} và Evaluation IoU {decimal(b["evaluation_iou"])} cho '
        f'**{integer(b["TP"])} TP**, **{integer(b["FP"])} FP**, **{integer(b["FN"])} FN**, precision **{pct(b["precision"],4)}**, '
        f'recall **{pct(b["recall"],4)}**, micro F1 **{pct(b["f1"])}** và macro F1 **{pct(b["macro_f1"])}**. '
        f'mAP@0,50:0,95 là **{pct(b["mAP50_95"])}**. AP@0,50 là **{pct(b["mAP50"])}**.',
        "",
        "Tái chấm dự đoán đã lưu khớp tuyệt đối số đếm từng video và từng lớp, "
        "và khớp mAP qua nội suy AP 101 điểm trên 10 ngưỡng IoU. "
        "Ở frame 000050 của huce_002, lớp pedestrian khớp **31 TP, 67 FP, 18 FN**.",
        "",
        "FCOS tính điểm bằng căn bậc hai của tích sigmoid điểm lớp và sigmoid centerness. "
        "Loại điểm ≤ 0,001, giữ tối đa 1.000 ứng viên mỗi mức FPN, giải mã và cắt hộp theo ảnh, chạy NMS riêng theo lớp ở IoU 0,50, "
        "rồi giữ tối đa 500 hộp mỗi ảnh. Áp dụng confidence 0,25 khi chấm trong ROI. "
        "Inference gốc chạy batch 4, FP32 và cho phép TF32, resize cạnh ngắn 800 và cạnh dài tối đa 1.333.",
        "",
        f'Checkpoint SHA-256 {verification["checkpoint_sha256"]}. [Kiểm tra baseline](baseline_verification.json).',
        "",
        "## Cấu hình được chọn","",
    ]
    if not a["H2"]:
        lines+=["Bảng hiện chỉ xếp cấu hình H1 trong khi H2 đang chạy.",""]
    lines += ["| Tiêu chí | Cấu hình | Micro F1 | Macro F1 | Giảm FP | Giữ TP | Δ recall | Δ Micro F1 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for key,title in [("micro_f1","Micro F1 cao nhất"),("macro_f1","Macro F1 cao nhất"),
                      ("fp_reduction_at_most_2pp_recall_loss","Giảm FP tối đa, mất recall ≤ 2 đpt")]:
        row=planned[key]
        lines.append(f'| {title} | {row_description(row)} | {pct(row["f1"])} | {pct(row["macro_f1"])} | '
                     f'{pct(row["fp_reduction"])} | {pct(row["tp_retention"])} | {pp(row["recall_delta"])} | {pp(row["f1_delta"])} |')
    lines+=["",
        "Micro F1 được tính từ tổng TP, FP và FN. Macro F1 là trung bình F1 của 5 lớp. H1 và H2 thay từng biến riêng. "
        "Ngưỡng chọn ở đây phục vụ chẩn đoán trên chính tập CampusFlow V268.",
        "",
        "## H1 · Điểm dự đoán","",
        f'Ngưỡng đạt micro F1 cao nhất trong H1 là **{decimal(h1["threshold"])}**, giảm **{pct(h1["fp_reduction"])}** FP, '
        f'giữ **{pct(h1["tp_retention"])}** TP, thay đổi F1 **{pp(h1["f1_delta"])}** và recall **{pp(h1["recall_delta"])}**. '
        'Sweep dùng dự đoán đã lưu. AP dùng toàn bộ danh sách điểm của detector, riêng với chỉ số tại ngưỡng vận hành.',
        "",
        "[Phân bố điểm TP/FP](plots/confidence_tp_fp_distribution.png) · [Precision–Recall](plots/precision_recall_curve.png) · "
        "[F1 theo confidence](plots/confidence_vs_precision_recall_f1.png) · [TP/FP/FN](plots/confidence_vs_tp_fp_fn.png)","",
    ]+detector_table("Confidence",a["H1"])
    lines+=["## H2 · NMS cùng lớp",""]
    if a["H2"]:
        chosen=a["H2_selected"]["micro_f1"]
        limit=a["H2_selected"]["fp_reduction_at_most_2pp_recall_loss"]
        original=next(row for row in a["H2"] if row["is_original"])
        best_ap=max(a["H2"],key=lambda row:row["mAP50_95"])
        nms_delta=verification["full_rerun_nms_0_50"]["map_delta"]
        bit_exact=verification["inference_pilot"]["predictions_bit_exact_frames"]
        lines += [
         f'Tái chạy checkpoint và dùng cùng ứng viên trước NMS cho 8 ngưỡng. Pilot GPU có {bit_exact}/120 khung khớp dự đoán gốc từng giá trị. '
         f'NMS 0,50 khớp số đếm từng lớp và từng video. Chênh lệch mAP@0,50:0,95 của baseline tái chạy là {nms_delta:+.3g} (thang 0–1).',
         "",
         f'Micro F1 cao nhất trong H2 ở **NMS {decimal(chosen["threshold"])}**, thay đổi **{pp(chosen["f1_delta"])}**. '
         f'Với giới hạn giảm recall 2 đpt, H2 chọn **NMS {decimal(limit["threshold"])}**, giảm **{pct(limit["fp_reduction"])}** FP '
         f'và giữ **{pct(limit["tp_retention"])}** TP. FP trùng đi từ **{integer(original["duplicate_FP"])}** xuống **{integer(limit["duplicate_FP"])}** '
         f'tại điểm này. FP trùng chiếm {pct(breakdown["duplicate"]/b["FP"])} FP baseline.',
         "",
         f'Xếp theo mAP@0,50:0,95, NMS {decimal(best_ap["threshold"])} đạt {pct(best_ap["mAP50_95"])}. '
         f'Ở confidence 0,25, micro F1 của cấu hình này là {pct(best_ap["f1"])}. Hai chỉ số trả lời hai câu hỏi khác nhau.',
         "",
         "Đếm hộp trước NMS sau lọc điểm 0,001 và top-k từng mức, đếm hộp sau NMS trước giới hạn 500. "
         "CSV ghi thêm số hộp sau giới hạn và sau ROI. Thời gian theo ngưỡng là ước tính GPU bằng CUDA events cho phần hậu xử lý dùng chung "
         "cộng NMS của ngưỡng đó, đo trong cùng sweep tới trước bước đổi hộp về tọa độ ảnh gốc. CSV ghi riêng thời gian wall của cả sweep, gồm đồng bộ và sao chép đầu ra baseline.",
         "",
         "[Chỉ số theo NMS](plots/nms_vs_precision_recall_f1.png) · [TP/FP/FN](plots/nms_vs_tp_fp_fn.png)",""
        ]+detector_table("NMS IoU",a["H2"])
        lines+=["| NMS | Hộp trước NMS | Hộp sau NMS | FP trùng | GPU ms/khung | mAP@0,50:0,95 | AP@0,50 |",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for row in a["H2"]:
            lines.append(f'| {decimal(row["threshold"])} | {integer(row["boxes_before_nms"])} | {integer(row["boxes_after_nms_before_cap"])} | '
                         f'{integer(row["duplicate_FP"])} | {decimal(row["estimated_postprocessing_gpu_ms_per_frame"],3)} | '
                         f'{pct(row["mAP50_95"])} | {pct(row["mAP50"])} |')
        lines+=[""]
    else:
        lines+=["Đang chạy lại inference với các ngưỡng NMS.",""]
    lines += [
        "## H3 · Độ nhạy với IoU và phân loại FP","",
        f'Trên cùng dự đoán baseline, giảm Evaluation IoU từ 0,50 xuống 0,25 làm TP tăng '
        f'**{integer(h3[0.25]["TP"]-h3[0.50]["TP"])}** và FP giảm **{integer(h3[0.50]["FP"]-h3[0.25]["FP"])}**. '
        'Chênh lệch đo độ nhạy với độ khớp hộp và chất lượng nhãn V268. Điểm và hộp dự đoán được giữ cố định.',
        "",
        "Mỗi FP được gán một loại theo thứ tự ưu tiên trong bảng. IoU xét các hộp tham chiếu thuộc 5 lớp trong ROI.",
        "",
        "| Loại | Quy tắc | FP | Tỷ lệ |","|---|---|---:|---:|",
    ]
    rules={
      "duplicate":"IoU cùng lớp ≥ 0,50 với hộp tham chiếu đã ghép trước đó.",
      "classification":"IoU khác lớp ≥ 0,50.",
      "localization":"IoU tốt nhất cùng lớp trong [0,10; 0,50).",
      "combined":"IoU tốt nhất khác lớp trong [0,10; 0,50).",
      "unmatched/background candidate":"IoU tốt nhất với bất kỳ lớp chấm nào < 0,10."
    }
    for kind,rule in rules.items():
        count=breakdown[kind]
        lines.append(f"| {kind} | {rule} | {integer(count)} | {pct(count/b['FP'])} |")
    lines += [
        "",
        "best_gt_id là chỉ số hộp trong danh sách nhãn gốc, bắt đầu từ 0 theo video và khung hình. gt_already_matched cho biết "
        "hộp có IoU cao nhất đã được ghép tại thời điểm xét dự đoán. Tệp chi tiết ghi thêm ID và trạng thái ghép của hộp cùng lớp tốt nhất. "
        "Một ứng viên không khớp có thể là báo nhầm, đối tượng thiếu nhãn hoặc hộp mô tả chưa đúng trong bản nháp.",
        "",
        "[Chi tiết từng FP (CSV nén gzip)](fp_details.csv.gz) · [IoU tối đa](plots/fp_max_iou_distribution.png) · "
        "[Phân loại FP theo lớp](plots/fp_error_breakdown.png) · [TP/FP/FN theo IoU](plots/evaluation_iou_vs_tp_fp_fn.png)",""
    ]+detector_table("Evaluation IoU",a["H3"])
    lines+=["## Lớp và video chịu ảnh hưởng","",
        f'Baseline có FP nhiều nhất ở lớp **{a["largest_baseline_fp_class"]}** và video **{a["largest_baseline_fp_video"]}**.',
        "",
        "Các nhóm giảm FP nhiều nhất theo số hộp tuyệt đối ở cấu hình có giới hạn giảm recall 2 đpt.","",
        "- Theo lớp " + ", ".join(f"{k} ({integer(v)})" for k,v in a["fp_change_under_recall_constraint_by_class"][:3]) + ".",
        "- Theo video " + ", ".join(f"{k} ({integer(v)})" for k,v in a["fp_change_under_recall_constraint_by_video"][:3]) + ".",
        "","## Kiểm chứng ngoài CampusFlow",""
    ]
    if "branch_effects" in a:
        heading=lines.index("## Kiểm chứng ngoài CampusFlow")
        effects=[]
        for group,effect in a["branch_effects"].items():
            if group=="H3":
                effects.append(f'- H3 có nhiều FP lệch hộp nhất ở {effect["class_name"]} ({integer(effect["localization_class"])}) '
                               f'và {effect["video"]} ({integer(effect["localization_video"])}).')
            else:
                effects.append(f'- {group} tại ngưỡng {decimal(effect["threshold"])} giảm nhiều FP nhất ở lớp '
                               f'{effect["class_name"]} ({integer(effect["drop_class"])}) và video '
                               f'{effect["video"]} ({integer(effect["drop_video"])}).')
        lines[heading:heading]=effects+[""]
    ext=[(split,OUT/f"external_visdrone_{split}.csv") for split in ("val","test-dev")]
    if all(path.exists() for _,path in ext):
        protocol=read_json(OUT/"external_validation_protocol.json")
        excluded=len(protocol["exact_train_or_val_duplicates_in_test_dev"])
        lines += [
          "Các cấu hình chọn trên CampusFlow được giữ cố định khi chấm VisDrone2019-DET val và test-dev. Validation từng dùng để chọn checkpoint. "
          "Test-dev là split ngoài huấn luyện và chọn checkpoint. Kiểm chứng dùng khung hình đầy đủ, mapping P04 và vùng Ignore nguồn theo P05.",
          "",
          f'Đối chiếu SHA-256 với train và val của cả BDD100K lẫn VisDrone tìm thấy **{excluded}** ảnh test-dev trùng chính xác. '
          'Kết quả đo khả năng chuyển sang VisDrone. Chưa có tập CampusFlow độc lập trong dữ liệu cục bộ.',
          "",
          "| Split | Số ảnh | Confidence | NMS | TP | FP | FN | Recall | Micro F1 | Macro F1 | mAP@0,50:0,95 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for split,path in ext:
            for row in read_csv(path):
                lines.append(f'| {split} | {integer(row["images"])} | {decimal(float(row["confidence"]))} | '
                             f'{decimal(float(row["nms_iou"]))} | {integer(row["TP"])} | {integer(row["FP"])} | '
                             f'{integer(row["FN"])} | {pct(float(row["recall"]))} | {pct(float(row["f1"]))} | '
                             f'{pct(float(row["macro_f1"]))} | {pct(float(row["mAP50_95"]))} |')
        lines+=[""]
        constrained=planned["fp_reduction_at_most_2pp_recall_loss"]
        ext_notes=[]
        for split,path in ext:
            rows=read_csv(path)
            base_row=next(row for row in rows if float(row["confidence"])==b["confidence"] and float(row["nms_iou"])==b["nms_iou"])
            candidate=next(row for row in rows if float(row["confidence"])==constrained["confidence"] and float(row["nms_iou"])==constrained["nms_iou"])
            recall_delta=float(candidate["recall"])-float(base_row["recall"])
            reduction=1-int(candidate["FP"])/int(base_row["FP"])
            ext_notes.append(f'{split} giảm FP {pct(reduction)}, thay đổi recall {pp(recall_delta)}')
        lines.append("Cấu hình chọn theo giới hạn recall trên CampusFlow có kết quả VisDrone như sau. " + ". ".join(ext_notes) + ".")
        lines.append("")
    else:
        lines+=["Kiểm chứng hai split VisDrone chưa hoàn tất.",""]
    lines+=["## Kết luận và bước tiếp theo","",
        f'- **H1.** Thay confidence đến {decimal(h1["threshold"])} cải thiện cân bằng precision–recall nếu xét micro F1, '
        f'với thay đổi {pp(h1["f1_delta"])} F1 và {pp(h1["recall_delta"])} recall. Khi mức bỏ sót bị ràng buộc, dùng điểm chọn theo giới hạn recall.'
    ]
    if a["H2"]:
        pick=a["H2_selected"]["fp_reduction_at_most_2pp_recall_loss"]
        lines.append(f'- **H2.** Giảm NMS tác động vào FP trùng và cũng có thể loại các vật thể đứng gần nhau. '
                     f'Trong giới hạn recall đã đặt, thay đổi riêng NMS giảm {pct(pick["fp_reduction"])} FP. ')
    lines.append(f'- **H3.** {integer(breakdown["localization"])} FP có dấu hiệu lệch hộp cùng lớp theo quy tắc này. '
                 f'Nới IoU đến 0,25 làm thêm {integer(h3[0.25]["TP"]-b["TP"])} hộp được tính là TP. '
                 'Rà hộp lệch và trường hợp chồng lấp thấp trên các lớp và video nhiều FP nhất. '
                 'Với pedestrian, kiểm tra riêng các hộp rider_candidate vì cách xử lý trong train và test khác nhau.')
    if (OUT/"videos/huce_002_baseline_h1_h2_h264.mp4").exists():
        lines += ["","[Video so sánh đồng bộ trên 120 khung của huce_002](videos/huce_002_baseline_h1_h2_h264.mp4). "
                  "H1 và H2 trong clip là cấu hình khác baseline có micro F1 cao nhất của từng nhánh."]
    lines += ["","[CSV H1](h1_confidence_sweep.csv) · [CSV H3](h3_evaluation_iou_sweep.csv)."]
    if a["H2"]:
        lines += ["","[CSV H2](h2_nms_sweep.csv)."]
    lines += ["","[Bảng tổng hợp Excel](experiment_summary.xlsx) · [Chi tiết theo lớp và video](per_class_metrics.csv) · "
              "[Tổng theo video](per_video_metrics.csv) · [Phân loại FP](fp_error_breakdown.csv).",""]
    lines += [
        "## Tái lập", "",
        "Chạy từ thư mục project bằng môi trường PyTorch/CUDA của M04. Bước chấm nhanh dùng NumPy và Numba. "
        "Bước xuất bảng dùng Matplotlib. Video cần FFmpeg có libx264. Workbook dùng Node.js và @oai/artifact-tool.",
        "",
        "    python campusflow_m04_ablation.py pilot",
        "    python campusflow_m04_ablation.py infer",
        "    python campusflow_m04_ablation_score.py baseline",
        "    python campusflow_m04_ablation_score.py nms",
        "    python campusflow_m04_ablation_report.py",
        "    python campusflow_m04_ablation_external.py",
        "    python campusflow_m04_ablation_video.py --ffmpeg <ffmpeg-executable>",
        "    python campusflow_m04_ablation_writeup.py",
        "",
        "Chạy campusflow_m04_ablation_workbook.mjs bằng Node.js từ thư mục cha của project với thư viện bảng tính có sẵn. "
        "Các tệp nms_cache và scoring_cache cho phép chấm lại từng video mà không chạy lại GPU. "
        "Checkpoint, dự đoán cũ và tệp nhãn V268 chỉ được đọc.",
        "",
    ]
    path=OUT/"experiment_report.md"
    temp=path.with_suffix(".part")
    temp.write_text("\n".join(lines),encoding="utf-8")
    temp.replace(path)


if __name__=="__main__":
    write_report()
