import sys,json,csv
sys.path.insert(0,'CampusFlow-MOT/scripts')
import evaluate_yolo_default_families as m
from score_reviewed25_sparse import evaluate_class
m.evaluate_class=evaluate_class
m.CLASSES.pop(2)
out=m.PROJECT/'reports/yolo_reviewed25_5class'
out.mkdir(exist_ok=True)
old=m.PROJECT/'reports/default_yolo_v8_v11_v26_m_20261207'
pred=m.PROJECT/'predictions'/old.name
videos=json.loads((m.DATASET/'dataset_manifest.json').read_text(encoding='utf-8'))['videos_included']
speed={r['model']:r['images_per_second'] for r in csv.DictReader((old/'summary.csv').open(encoding='utf-8-sig'))}
results=[]
for model,_ in m.MODEL_SPECS:
 print('Scoring',model,flush=True)
 r=m.evaluate_predictions(model,pred/model,videos)
 r['images_per_second']=float(speed[model])
 results.append(r)
 (out/'metrics.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
 print(model,r['gt'],r['f1_micro_iou50_conf_0_25'],flush=True)
import analyze_yolo_errors as a
a.benchmark.DATASET=m.DATASET
a.benchmark.PREDICTIONS=pred
a.benchmark.REPORT=out
a.OUT=out/'error_analysis'
a.INCLUDED_CLASSES=set(m.CLASSES.values())
a.main()
import summarize_yolo_errors as s
s.OUT=a.OUT
s.main()

