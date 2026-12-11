import csv,json
from pathlib import Path
import evaluate_yolo_default_families as m
from score_reviewed25_sparse import evaluate_class

m.evaluate_class=evaluate_class
m.CLASSES.pop(2)
report=m.PROJECT/'reports/yolo_reviewed25_5class'
baseline={r['model']:r for r in json.loads((report/'metrics.json').read_text(encoding='utf-8'))}
pred=m.PROJECT/'predictions/default_yolo_v8_v11_v26_m_20261207'
videos=json.loads((m.DATASET/'dataset_manifest.json').read_text(encoding='utf-8'))['videos_included']
rows=[]
for model,_ in m.MODEL_SPECS:
    print('Tuning', model, flush=True)
    result=m.evaluate_predictions(model,pred/model,videos)
    for name, cls in result['per_class'].items():
        old=baseline[model]['per_class'][name]
        for k in ('gt','tp_at_iou50_conf_0_25','fp_at_iou50_conf_0_25','fn_at_iou50_conf_0_25'):
            assert cls[k]==old[k]
        best=cls['tuned_confidence']
        default=old['f1_at_iou50_conf_0_25']
        assert best['f1']>=default-1e-12
        row=dict(model=model, detection_class=name, matching_iou=.5, baseline_f1=default, **best)
        rows.append(row)
        print(row,flush=True)
    with (report/'tuned_confidence_iou50.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
