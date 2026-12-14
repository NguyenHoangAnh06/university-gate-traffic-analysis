"""Compare a parked vehicle's appearance before, during and after an ID gap."""
import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from redetect_vehicle_observation_gaps import PROJECT, REVIEW, extract_frames, read_csv
from resolve_vutm_bus_identity_switches import iou


def sample_times(case):
    a, b = case['left'], case['right']
    return [case['samples'][0]['frame'], a,
            *(round(a + (b-a)*f) for f in (.25, .50, .75)),
            b, case['samples'][-1]['frame']]


def parked_similarity(parked_frame, other_frames, box):
    x, y, u, v = box
    w, h = u-x, v-y
    x, y, u, v = map(round, (x+.10*w, y+.12*h, u-.10*w, v-.10*h))
    patch = parked_frame[y:v, x:u]
    if min(patch.shape) < 8 or patch.std() < 8:
        return []
    margin = max(5, round(.10 * min(w, h)))
    scores = []
    for img in other_frames:
        area = img[max(0,y-margin):v+margin, max(0,x-margin):u+margin]
        grid = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
        scores.append(round(float(grid.max()), 3))
    return scores


def render(clip, cases, folder):
    if not cases:
        return []
    video = clip['video_id']
    frames = sorted({i for case in cases for i in sample_times(case)})
    numbers = {i: j for j, i in enumerate(frames, 1)}
    summary = []
    panels = []
    with tempfile.TemporaryDirectory() as directory:
        cache = Path(directory)
        extract_frames(clip, frames, cache)
        for rank, case in enumerate(cases, 1):
            samples = {r['frame']:r['box']['xyxy'] for r in case['samples']}
            boxes = np.array(list(samples.values()))
            x0, y0 = np.maximum(0, boxes[:,:2].min(axis=0).astype(int) - 35)
            x1, y1 = boxes[:,2:].max(axis=0).astype(int) + 36
            offset = [x0, y0, x0, y0]
            times = sample_times(case)
            images = [cv2.imread(str(cache/f'{numbers[i]:04d}.jpg'))[y0:y1,x0:x1].copy()
                      for i in times]
            slow_before = case['before_speed'] < case['after_speed']
            parked_i = 1 if slow_before else 5
            parked = samples[times[parked_i]]
            motion_indexes = (5,6) if slow_before else (0,1)
            moving = [samples[times[j]] for j in motion_indexes]
            grayscale = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in images]
            scores = parked_similarity(grayscale[parked_i],
                                       [grayscale[j] for j in motion_indexes],
                                       np.array(parked)-offset)
            overlap = max(iou(parked, box) for box in moving)
            summary.append({'rank':rank, 'track_id':case['track_id'], 'frames':times,
                            'parked_patch_similarity':scores, 'parked_moving_iou':round(overlap,3)})
            row = []
            for j, (i, img) in enumerate(zip(times, images)):
                if j in motion_indexes:
                    p,q,r,s = map(round,np.array(parked)-offset)
                    for point in ((p,q),(p,s),(r,q),(r,s)):
                        cv2.drawMarker(img,point,(255,170,65),cv2.MARKER_CROSS,7,1)
                if i in samples:
                    p,q,r,s = map(round,np.array(samples[i])-offset)
                    cv2.rectangle(img,(p,q),(r,s),(65,255,65) if j < 3 else (45,230,255),1)
                panel = cv2.resize(img,(215,145))
                cv2.putText(panel,f'{rank} / {i} / {case["track_id"]}',(4,15),0,.46,(0,0,0),3)
                cv2.putText(panel,f'{rank} / {i} / {case["track_id"]}',(4,15),0,.46,(255,255,255),1)
                row.append(panel)
            panels.append(np.hstack(row))
    for start in range(0,len(panels),5):
        path = folder / f'{video}_{start//5+1:02d}.jpg'
        assert cv2.imwrite(str(path), np.vstack(panels[start:start+5]))
    print(video,len(cases),len(frames),flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, required=True)
    parser.add_argument('--candidates', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    source = args.candidates or REVIEW / f'parked_moving_boundaries_v{args.version}.json'
    cases = json.loads(source.read_text(encoding='utf-8'))
    folder = args.output or REVIEW / f'parked_moving_context_v{args.version}'
    folder.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = {c['video_id']:pool.submit(render,c,cases[c['video_id']],folder)
                 for c in read_csv(PROJECT / 'data/manifest.csv')}
        results = {v: job.result() for v,job in tasks.items()}
    (folder/'scores.json').write_text(json.dumps(results,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
