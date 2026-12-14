"""Compare tracker association using fixed HUST_002 detector proposals."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import ultralytics
from ultralytics.cfg import get_cfg
from ultralytics.engine.results import Boxes
from ultralytics.trackers import BOTSORT, BYTETracker, TRACKTRACK

from draft_full_video_proposals import make_tracker, ids_from_tracker

project = Path(__file__).resolve().parents[1]
run = project / 'review/model_detector_all13/yolo26x_1920_10fps'
out = project / 'review/tracker_comparison/hust_002'
out.mkdir(parents=True, exist_ok=True)
frames = [json.loads(line) for line in (run/'hust_002.jsonl').read_text(encoding='utf-8').splitlines()]
classes = ['person','motorcycle','car','bus','truck','bicycle']
types = {'bytetrack':BYTETracker,'botsort':BOTSORT,'tracktrack':TRACKTRACK}
summary = {}
for method,kind,split,buffer in [
    ('bytetrack','bytetrack',False,30), ('botsort','botsort',False,30),
    ('tracktrack','tracktrack',False,30), ('botsort_by_class','botsort',True,30),
    ('botsort_by_class_long','botsort',True,60),
]:
    trackers = [make_tracker(kind,Path(ultralytics.__file__).parent,get_cfg,types,buffer/3)
                for _ in range(len(classes) if split else 1)]
    state = defaultdict(list)
    labels = defaultdict(set)
    duplicate = 0
    assigned = Counter()
    total = Counter()
    with (out/f'{method}.jsonl').open('w',encoding='utf-8') as stream:
        for i,frame in enumerate(frames):
            rows = frame['detections']
            class_ids = [classes.index(row['class']) for row in rows]
            matrix = np.asarray([[*row['xyxy'],row['conf'],cid] for row,cid in zip(rows,class_ids)],dtype=np.float32).reshape(-1,6)
            for j,tracker in enumerate(trackers):
                positions = [k for k,cid in enumerate(class_ids) if cid==j] if split else list(range(len(rows)))
                mapping = ids_from_tracker(tracker.update(Boxes(matrix[positions],(1080,1920))))
                for local,track in mapping.items():
                    if 0 <= local < len(positions):
                        rows[positions[local]]['track_id'] = track*len(trackers)+j
            seen = set()
            for row in rows:
                category = row['class']
                total[category] += 1
                track = row.get('track_id')
                if track is not None:
                    assigned[category] += 1
                    duplicate += track in seen
                    seen.add(track)
                    state[track].append(i)
                    labels[track].add(category)
            stream.write(json.dumps(frame,separators=(',',':'))+'\n')
            if i in (0,936,1871):
                image = cv2.imread(str(run/'cvat_clean_frames'/f'hust_002_{i:05}.jpg'))
                if image is not None:
                    for row in rows:
                        track = row.get('track_id')
                        if track is None or row['class'] != 'motorcycle':
                            continue
                        x,y,u,v = map(round,row['xyxy'])
                        color = tuple(60+(track*k)%195 for k in (37,73,113))
                        cv2.rectangle(image,(x,y),(u,v),color,2)
                        cv2.putText(image,str(track),(x,max(15,y-2)),0,.62,color,2)
                    cv2.imwrite(str(out/f'{method}_{i:05}.jpg'),image)
            for row in rows:
                row.pop('track_id',None)
    summary[method] = {
        'assigned': dict(assigned), 'total':dict(total),'tracks':len(state),
        'one_frame':sum(len(times)==1 for times in state.values()),
        'mixed_classes':sum(len(names)>1 for names in labels.values()),
        'duplicate_ids_in_frame':duplicate,
        'motorcycle_tracks':sum('motorcycle' in names for names in labels.values()),
        'motorcycle_gaps_recovered':sum(b-a>1 for track,times in state.items() if 'motorcycle' in labels[track] for a,b in zip(times,times[1:])),
        'motorcycle_median_track_frames':float(np.median([len(state[t]) for t,n in labels.items() if 'motorcycle' in n])),
    }
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(method,summary[method],flush=True)

