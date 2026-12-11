"""Find moving small vehicles in short gaps by matching both image anchors."""
import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from redetect_vehicle_observation_gaps import PROJECT, REVIEW, extract_frames, read_csv, render_panels
from resolve_vutm_bus_identity_switches import iou


def match(source, target, anchor, predicted):
    x, y, u, v = anchor
    w, h = u - x, v - y
    left, top, right, bottom = map(round, (x + .10*w, y + .16*h, u - .10*w, v - .12*h))
    template = source[top:bottom, left:right]
    if min(template.shape) < 7 or template.std() < 9:
        return None
    expected = np.rint(np.array([left, top]) + (np.array(predicted[:2]) - [x, y])).astype(int)
    radius = max(5, round(min(w, h) * .35))
    low = np.maximum(0, expected - radius)
    high = np.minimum(np.array(target.shape[::-1]) - template.shape[::-1], expected + radius)
    if np.any(high - low < 4):
        return None
    search = target[low[1]:high[1]+template.shape[0], low[0]:high[0]+template.shape[1]]
    surface = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, peak = cv2.minMaxLoc(surface)
    px, py = peak
    shift = np.array(peak) + low - [left, top]
    # A broad peak is valid. Compare with distinct locations outside that peak.
    separation = max(3, round(min(w, h)*.16))
    surface[max(0, py-separation):py+separation+1, max(0, px-separation):px+separation+1] = -1
    if score < .70 or score - surface.max() < .08:
        return None
    return (np.array(anchor) + np.tile(shift, 2)).tolist(), round(score, 4)


def center(box):
    return (np.array(box[:2]) + box[2:]) / 2


def inspect(clip, cases, output):
    video = clip['video_id']
    if not cases:
        return []
    times = sorted({i for case in cases for i in range(case['left'], case['right']+1)})
    numbers = {i: j for j, i in enumerate(times, 1)}
    passed = []
    with tempfile.TemporaryDirectory() as directory:
        cache = Path(directory)
        extract_frames(clip, times, cache)
        for case in cases:
            a, b = [r['xyxy'] for r in case['anchors']]
            left, right = case['left'], case['right']
            # Exclude locations where a stationary background patch can explain both anchors.
            if np.linalg.norm(center(a) - center(b)) < max(6, .23 * min(a[2]-a[0], a[3]-a[1])):
                continue
            x = max(0, int(min(a[0], b[0]))-28)
            y = max(0, int(min(a[1], b[1]))-28)
            u = round(max(a[2], b[2]))+29
            v = round(max(a[3], b[3]))+29
            offset = np.array([x, y, x, y])
            gray = {i: cv2.imread(str(cache / f'{numbers[i]:04d}.jpg'), cv2.IMREAD_GRAYSCALE)[y:v, x:u]
                    for i in range(left, right+1)}
            aa, bb = (np.array(q) - offset for q in (a, b))
            checks = (match(gray[left], gray[right], aa, bb), match(gray[right], gray[left], bb, aa))
            if not all(checks) or min(iou(m[0], q) for m, q in zip(checks, (bb, aa))) < .73:
                continue
            observations = []
            for entry in case['observations']:
                i = entry['frame']
                guess = np.array(entry['predicted']) - offset
                forward = match(gray[left], gray[i], aa, guess)
                backward = match(gray[right], gray[i], bb, guess)
                if not forward or not backward or iou(forward[0], backward[0]) < .76:
                    break
                box = (np.mean([forward[0], backward[0]], axis=0) + offset).round(2).tolist()
                if iou(box, entry['predicted']) < .74:
                    break
                observations.append({**entry, 'chosen': {'xyxy': box},
                                     'image_scores': [forward[1], backward[1]], 'evidence': 'template'})
            else:
                passed.append({**case, 'observations': observations})
        render_panels(cache, numbers, passed, output, video)
    print(video, len(passed), 'of', len(cases), flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, required=True)
    args = parser.parse_args()
    source = json.loads((REVIEW / f'observation_gaps_v{args.version}.json').read_text(encoding='utf-8'))
    output = REVIEW / f'observation_template_review_v{args.version}'
    output.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = {clip['video_id']: pool.submit(inspect, clip, source[clip['video_id']]['image_candidates'], output)
                 for clip in read_csv(PROJECT / 'data/manifest.csv')}
        results = {video: task.result() for video, task in tasks.items()}
    (output / 'candidates.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
