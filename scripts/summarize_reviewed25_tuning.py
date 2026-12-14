import csv,json
from pathlib import Path

p=Path(__file__).resolve().parents[1]/'reports/yolo_reviewed25_5class'
with (p/'tuned_confidence_and_extra_nms.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
with (p/'tuned_confidence_iou50.csv').open(encoding='utf-8-sig') as f:
    conf_only={(r['model'],r['detection_class']):r for r in csv.DictReader(f)}
bests={}
for row in rows:
    key=row['model'],row['detection_class']
    if row['extra_nms_iou']=='off':
        for field in ('f1','tp','fp','fn'):
            assert abs(float(row[field])-float(conf_only[key][field]))<1e-12,(key,field)
    if key not in bests or float(row['f1'])>float(bests[key]['f1']):
        bests[key]=row
assert len(rows)==105 and len(bests)==15
with (p/'best_f1_by_class.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(bests.values())
for key,row in bests.items():
    print(*key,row['conf'],row['extra_nms_iou'],f'{float(row["baseline_f1"]):.2%}',f'{float(row["f1"]):.2%}')
for model in dict.fromkeys(r['model'] for r in rows):
    tp,fp,fn=(sum(int(r[x]) for r in bests.values() if r['model']==model) for x in ('tp','fp','fn'))
    print(model,'micro at individual class optima',f'{2*tp/(2*tp+fp+fn):.2%}')
