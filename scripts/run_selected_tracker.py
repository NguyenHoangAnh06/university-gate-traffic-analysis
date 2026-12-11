"""Run the selected class-specific BoT-SORT configuration on all 13 videos."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import ultralytics
from ultralytics.cfg import get_cfg
from ultralytics.engine.results import Boxes
from ultralytics.trackers import BOTSORT

from draft_full_video_proposals import make_tracker, ids_from_tracker

project = Path(__file__).resolve().parents[1]
run = project / 'review/model_detector_all13/yolo26x_1920_10fps'
out = project / 'review/tracker_all13/botsort_by_class_60'
out.mkdir(parents=True, exist_ok=True)
classes = ['person','motorcycle','car','bus','truck','bicycle']
types = {'botsort': BOTSORT}
progress = json.loads((run/'progress.json').read_text(encoding='utf-8'))
summary = {}
for video, counts in progress['videos'].items():
    expected = counts['frames_total']
    frames = [json.loads(line) for line in (run/f'{video}.jsonl').read_text(encoding='utf-8').splitlines()]
    print('Running',video,expected,flush=True)
    kind, split, buffer = 'botsort', True, 60
    trackers = [make_tracker(kind,Path(ultralytics.__file__).parent,get_cfg,types,buffer/3)
                for _ in range(len(classes) if split else 1)]
    state = defaultdict(list)
    labels = defaultdict(set)
    duplicate = 0
    assigned = Counter()
    total = Counter()
    with (out/f'{video}.partial').open('w',encoding='utf-8') as stream:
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
            for row in rows:
                row.pop('track_id',None)
    summary[video] = {
        'assigned': dict(assigned), 'total':dict(total),'tracks':len(state),
        'one_frame':sum(len(times)==1 for times in state.values()),
        'mixed_classes':sum(len(names)>1 for names in labels.values()),
        'duplicate_ids_in_frame':duplicate,
        'motorcycle_tracks':sum('motorcycle' in names for names in labels.values()),
        'motorcycle_gaps_recovered':sum(b-a>1 for track,times in state.items() if 'motorcycle' in labels[track] for a,b in zip(times,times[1:])),
        'motorcycle_median_track_frames':float(np.median([len(state[t]) for t,n in labels.items() if 'motorcycle' in n])),
    }
    if len(frames) != expected or duplicate or summary[video]['mixed_classes']:
        raise RuntimeError(f'{video}: invalid frame count or track IDs')
    (out/f'{video}.partial').replace(out/f'{video}.jsonl')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(video,summary[video],flush=True)


