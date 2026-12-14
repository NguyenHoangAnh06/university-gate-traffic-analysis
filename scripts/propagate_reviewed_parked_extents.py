"""Transfer a reviewed parked scooter's extent to nearby source frames."""
import argparse
import json
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from audit_nested_parked_vehicle_boxes import ROOT, REVIEW
from audit_vehicle_observation_gaps import coverage
from propagate_vehicle_gap_boxes import propagate
from redetect_vehicle_observation_gaps import PROJECT, extract_frames, read_csv
from repair_reviewed_compound_box_extents import PAIRS
from resolve_vutm_bus_identity_switches import iou


DEFAULT_BOUNDS = ((.09, .45), (-.20, .22), (.71, 1.14), (.38, .87))
REVIEWED_V71 = {
    'hust_002': ((18373, 19897), ((-.07, .16), (.15, .49), (.59, .85), (.89, 1.12)), .42),
    'vutm_001': ((55711, 55855), ((-.05, .06), (-.10, .15), (.80, 1.12), (.34, .54)), .43),
    'vutm_002': ((22669, 25405), ((.07, .26), (-.09, .11), (.88, 1.11), (.39, .61)), .41),
}


def plausible(box, original, neighbor, bounds=DEFAULT_BOUNDS, max_overlap=.28):
    x, y, u, v = original
    w, h = u - x, v - y
    ratios = [(value - origin) / scale for value, origin, scale in
              zip(box, (x,y,x,y), (w,h,w,h))]
    return (all(low <= value <= high for value, (low, high) in zip(ratios, bounds))
            and coverage(box, original) >= .79 and iou(box, neighbor) <= max_overlap)


def review_panel(image, edits):
    original = edits['before']['xyxy']
    for key, row, color in [('before', edits['before'], (0,230,255)),
                            ('neighbor', edits['neighbor'], (45,255,45)),
                            ('after', edits['after'], (255,145,70))]:
        x,y,u,v = map(round,row['xyxy'])
        cv2.rectangle(image,(x,y),(u,v),color,2)
    x,y,u,v = map(round,original)
    crop = image[max(0,y-36):v+38,max(0,x-48):u+48]
    panel = cv2.resize(crop,(254,170))
    title = f"{edits['frame']} / {edits['before']['track_id']}"
    cv2.putText(panel,title,(6,17),0,.52,(0,0,0),3)
    cv2.putText(panel,title,(6,17),0,.52,(255,255,255),1)
    return panel


def inspect(clip, used, source, output, profile):
    video = clip['video_id']
    (large, separate), bounds, max_overlap = profile
    track = {}
    neighbors = {}
    with (source/f'{video}.jsonl').open(encoding='utf-8') as stream:
        for i,line in enumerate(stream):
            if i not in used:
                continue
            frame = json.loads(line)
            assert i == int(frame['canonical_frame_index'])
            ids = {r['track_id']:r for r in frame['detections'] if r.get('track_id') is not None}
            assert large in ids and separate in ids
            if any(r.get('rider_vehicle_track_id') == large for r in frame['detections']):
                continue
            track[i] = ids[large]
            neighbors[i] = ids[separate]
    anchors = {i:r for i,r in track.items() if r.get('track_repair') == 'reviewed_parked_extent'}
    if not anchors:
        return []
    times = sorted(track)
    numbers = {i:n for n,i in enumerate(times,1)}
    extents = np.array([r['xyxy'] for r in (*track.values(),*neighbors.values())])
    x, y = [max(0,int(n)-58) for n in extents[:,:2].min(axis=0)]
    u, v = [round(n)+59 for n in extents[:,2:].max(axis=0)]
    offsets = (x,y,x,y)
    accepted = []
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)
        extract_frames(clip,times,cache)
        grayscale = {i:cv2.imread(str(cache/f'{numbers[i]:04d}.jpg'),cv2.IMREAD_GRAYSCALE)[y:v,x:u]
                     for i in times}
        local = {i:[p-q for p,q in zip(row['xyxy'],offsets)] for i,row in anchors.items()}
        for i,original in track.items():
            if i in anchors:
                continue
            ranked = sorted((j for j in anchors if abs(i-j) <= 14), key=lambda j:(abs(i-j),j))[:4]
            matches = []
            for j in ranked:
                estimate = propagate(grayscale[j],grayscale[i],local[j])
                if estimate is None:
                    continue
                returning = propagate(grayscale[i],grayscale[j],estimate)
                if returning is None or iou(returning,local[j]) < .87:
                    continue
                box = [round(a+b,2) for a,b in zip(estimate,offsets)]
                if plausible(box, original['xyxy'], neighbors[i]['xyxy'], bounds, max_overlap):
                    matches.append((j,box))
            consensus = [(j,box) for j,box in matches
                         if sum(iou(box,q) >= .85 for _,q in matches) >= 2]
            if len(consensus) < 2:
                continue
            estimated = np.median([q for _,q in consensus],axis=0).round(2).tolist()
            if not plausible(estimated, original['xyxy'], neighbors[i]['xyxy'], bounds, max_overlap):
                continue
            after = {**original,'xyxy':estimated,'track_repair':'reviewed_parked_extent_flow'}
            if all(anchors[j].get('occluded_candidate') for j, _ in consensus):
                after['occluded_candidate'] = True
            if estimated[0] <= .5 and all(anchors[j].get('truncated_candidate') for j, _ in consensus):
                after['truncated_candidate'] = True
            accepted.append({'frame':i,'anchors':[j for j,_ in consensus],'before':original,
                             'neighbor':neighbors[i],'after':after})
        for start in range(0,len(accepted),16):
            subset = accepted[start:start+16]
            panels = [review_panel(cv2.imread(str(cache/f"{numbers[r['frame']]:04d}.jpg")),r)
                      for r in subset]
            panels.extend([np.zeros_like(panels[0])]*(-len(panels)%4))
            assert cv2.imwrite(str(output/f'{video}_{start//16+1}.jpg'),
                               np.vstack([np.hstack(panels[j:j+4]) for j in range(0,len(panels),4)]))
    print(video,len(accepted),'of',len(track)-len(anchors),flush=True)
    return accepted


def write(path, candidates, target):
    edits = {item['frame']: item for item in candidates}
    assert len(edits) == len(candidates)
    temporary = target / path.with_suffix('.partial').name
    counts = Counter()
    with path.open(encoding='utf-8') as src, temporary.open('w',encoding='utf-8') as dst:
        for i,line in enumerate(src):
            frame = json.loads(line)
            assert i == int(frame['canonical_frame_index'])
            rows = frame['detections']
            item = edits.pop(i,None)
            if item:
                [j] = [k for k,row in enumerate(rows) if row == item['before']]
                assert item['neighbor'] in rows and item['after']['track_id'] == rows[j]['track_id']
                rows[j] = item['after']
                counts['extent_propagated'] += 1
                line = json.dumps(frame,separators=(',', ':'))+'\n'
            counts.update(frames=1,boxes=len(rows))
            dst.write(line)
    assert not edits
    temporary.replace(target/path.name)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, choices=(54, 71), default=54)
    parser.add_argument('--approve', type=Path)
    args = parser.parse_args()
    source = ROOT / f'botsort_by_class_60_repaired_v{args.version}'
    target = ROOT / f'botsort_by_class_60_repaired_v{args.version + 1}'
    output = REVIEW / f'parked_extent_flow_v{args.version}'
    profiles = ({v: (pair, DEFAULT_BOUNDS, .28) for v, pair in PAIRS.items()}
                if args.version == 54 else REVIEWED_V71)
    paths = sorted(source.glob('*.jsonl'))
    assert len(paths) == 13
    if not args.approve:
        output.mkdir(exist_ok=True)
        pair_version = 53 if args.version == 54 else 69
        pairs = json.loads((REVIEW/f'nested_parked_vehicle_boxes_v{pair_version}.json').read_text(encoding='utf-8'))
        cv2.setNumThreads(2)
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = {}
            for clip in read_csv(PROJECT/'data/manifest.csv'):
                v = clip['video_id']
                if v in profiles:
                    pair = set(profiles[v][0])
                    [case] = [c for c in pairs[v] if {c['suspect_id'],c['reference_id']} == pair]
                    jobs[v] = pool.submit(inspect, clip, set(case['near_frames']), source, output, profiles[v])
            candidates = {v:job.result() for v,job in jobs.items()}
        (output/'candidates.json').write_text(json.dumps(candidates,indent=2),encoding='utf-8')
        return
    catalog = json.loads((output/'candidates.json').read_text(encoding='utf-8'))
    approval = json.loads(args.approve.read_text(encoding='utf-8'))
    assert approval.keys() <= catalog.keys()
    selected = {}
    for v, frames in approval.items():
        index = {r['frame']:r for r in catalog[v]}
        assert len(set(frames)) == len(frames)
        selected[v] = [index[i] for i in frames]
    target.mkdir(exist_ok=True)
    totals = Counter()
    for path in paths:
        totals.update(write(path,selected.get(path.stem,[]),target))
    prior = json.loads((source/'audit.json').read_text(encoding='utf-8'))['counts']
    assert totals['frames'] == prior['frames'] and totals['boxes'] == prior['boxes']
    assert totals['extent_propagated'] > 0
    (target/'audit.json').write_text(json.dumps({'counts':dict(totals),'changes':selected},indent=2),
                                    encoding='utf-8')
    print(dict(totals),flush=True)


if __name__ == '__main__':
    main()
