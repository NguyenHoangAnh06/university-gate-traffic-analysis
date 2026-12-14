import csv
import json
from pathlib import Path
from collections import Counter
from docx import Document
from docx.shared import Inches

project = Path(__file__).resolve().parents[1]
report = project / 'reports/yolo_reviewed25_5class'
errors = report / 'error_analysis'
old = project / 'reports/default_yolo_v8_v11_v26_m_20261207/error_analysis/Bao_cao_loi_detect_YOLO_5_lop.docx'
doc = Document(old)
metrics = json.loads((report / 'metrics.json').read_text(encoding='utf-8'))
def read(name):
    with (errors / name).open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))
def pct(value):
    return f'{value:.2%}'.replace('.', ',')
def number(value):
    return f'{value:,}'.replace(',', '.')
def prf(tp, fp, fn):
    return (pct(tp/(tp+fp)), pct(tp/(tp+fn)), pct(2*tp/(2*tp+fp+fn)))
def fill(table, values):
    for row, vals in zip(table.rows[1:], values, strict=True):
        for cell, val in zip(row.cells, vals, strict=True):
            cell.paragraphs[0].runs[0].text = str(val)
def replace(prefix, value):
    par = next(p for p in doc.paragraphs if p.text.startswith(prefix))
    par.runs[0].text = value
    for run in par.runs[1:]:
        run.text = ''

ref = read('reference_errors.csv')
pred = read('unmatched_predictions.csv')
runs = read('miss_runs_at_least_1s.csv')
videos = [row.cells[0].text.lower() for row in doc.tables[3].rows[1:]]
tp, fp, fn = Counter(), Counter(), Counter()
neu = Counter()
for r in ref:
    key = r['model'], r['video']
    (tp if r['outcome']=='matched' else fn)[key] += int(r['count'])
    if key == ('yolov8m', 'neu_001'):
        neu[r['class'], r['size'], r['outcome']] += int(r['count'])
for r in pred:
    fp[r['model'], r['video']] += int(r['count'])
for m in metrics:
    assert tuple(sum(c[m['model'],v] for v in videos) for c in (tp,fp,fn)) == tuple(m[k] for k in ('tp','fp','fn'))

def focus(name, label):
    n = sum(v for (c,s,o),v in neu.items() if c==name and s=='small')
    return (label,pct(1-neu[name,'small','matched']/n),*(number(sum(v for (c,s,o),v in neu.items() if c==name and o==outcome)) for outcome in ('below confidence','localization')))

focus_rows=[focus('person','Người'),focus('motorcycle','Xe máy')]
fill(doc.tables[1],focus_rows)
replace('Trên NEU_001',f'Trên NEU_001, YOLOv8m bỏ sót {focus_rows[0][1]} box người nhỏ và {focus_rows[1][1]} box xe máy nhỏ so với nhãn được rà soát.')
replace('11 video',f'Bộ nhãn final_v268_truck_bus_reviewed_25 gồm 11 video, 21.927 frame ở 10 FPS. Trong ROI có {number(metrics[0]["gt"])} box tham chiếu thuộc 5 lớp. Phép tính bỏ qua xe đạp. Ghép box cùng lớp tại confidence ≥ 0,25 và IoU ≥ 0,50. HUST_001, NEU_001 và HUCE_001 thuộc nhóm tối hoặc chạng vạng.')
cell=doc.tables[0].rows[-1].cells[1]
cell.text=f'Cùng track ID xuất hiện qua các frame liền nhau nhưng YOLO không có box ghép. Có {number(len(runs))} lượt từ 1 giây trở lên, gộp ba model.'
longest=next(r for r in runs if r['model']=='yolov8m' and r['video']=='neu_001')
replace('Hai cột đếm',f'Hai cột đếm cuối gồm mọi kích thước. Lượt dài nhất trên NEU_001 của YOLOv8m kéo dài {longest["seconds"].replace(".",",")} giây, track {longest["track_id"]}, frame {longest["start_frame"]}–{longest["end_frame"]}.')
examples=read('examples.csv')
sample=next(r for r in examples if r['model']=='yolov8m' and r['class']=='motorcycle' and r['outcome']=='below confidence')
shape=doc.inline_shapes[0]
image_id=shape._inline.graphic.graphicData.pic.blipFill.blip.embed
doc.part.related_parts[image_id]._blob=(errors/'examples'/sample['image']).read_bytes()
replace('NEU_001, frame',f'NEU_001, frame {sample["frame"]}. Box xanh là nhãn tham chiếu. Box cam là dự đoán YOLOv8m dưới ngưỡng 0,25.')
replace('Có 72 ảnh',f'Có {len(examples)} ảnh mẫu NEU_001. Số liệu đo mức khớp với bộ nhãn tham chiếu đã rà soát.')
replace('Các CSV được', 'Các CSV và ảnh mẫu nằm trong thư mục error_analysis bên cạnh báo cáo này.')
replace('Mỗi ô', 'Mỗi ô theo thứ tự Precision / Recall / F1 trên bộ nhãn đã rà soát.')
display=['YOLOv8m','YOLO11m','YOLO26m']
fill(doc.tables[2], [(name,*prf(m['tp'],m['fp'],m['fn']),pct(m['map50']),pct(m['map50_95']),f'{m["images_per_second"]:.1f}'.replace('.',',')) for name,m in zip(display,metrics)])
fill(doc.tables[3], [(v.upper(),*prf(tp['yolov8m',v],fp['yolov8m',v],fn['yolov8m',v])) for v in videos])
fill(doc.tables[4], [(label,number(metrics[0]['per_class'][key]['gt']),*(' / '.join(prf(*(m['per_class'][key][f'{k}_at_iou50_conf_0_25'] for k in ('tp','fp','fn')))) for m in metrics)) for key,label in [('person','Người'),('motorcycle','Xe máy'),('car','Ô tô'),('bus','Xe buýt'),('truck','Xe tải')]])
doc.save(report/'Bao_cao_loi_detect_YOLO_reviewed25_5_lop.docx')
print('Updated Word:',len(doc.tables),'tables,',len(doc.inline_shapes),'image')
