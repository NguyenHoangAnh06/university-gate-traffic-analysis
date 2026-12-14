"""Propose short missing boxes from forward and backward optical flow."""
import argparse
import json
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from redetect_vehicle_observation_gaps import PROJECT, REVIEW, extract_frames, read_csv, render_panels
from resolve_vutm_bus_identity_switches import iou


def propagate(origin, target, box):
    x, y, u, v = box
    w, h = u - x, v - y
    mask = np.zeros_like(origin)
    mask[max(0, round(y + .17 * h)):round(v - .13 * h),
         max(0, round(x + .13 * w)):round(u - .13 * w)] = 255
    points = cv2.goodFeaturesToTrack(origin, maxCorners=36, qualityLevel=.018, minDistance=3,
                                     mask=mask, blockSize=3)
    if points is None or len(points) < 8:
        return None
    params = {'winSize': (21, 21), 'maxLevel': 3}
    moved, forward, _ = cv2.calcOpticalFlowPyrLK(origin, target, points, None, **params)
    if moved is None:
        return None
    returned, backward, _ = cv2.calcOpticalFlowPyrLK(target, origin, moved, None, **params)
    if returned is None:
        return None
    valid = (forward.ravel() == 1) & (backward.ravel() == 1)
    valid &= np.linalg.norm(returned - points, axis=2).ravel() <= 1.10
    p, q = points.reshape(-1, 2)[valid], moved.reshape(-1, 2)[valid]
    if len(p) < max(7, np.ceil(len(points) * .55)):
        return None
    affine, inliers = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC,
                                                ransacReprojThreshold=1.65)
    if affine is None or int(inliers.sum()) < max(7, len(p) * .72):
        return None
    support = p[inliers.ravel().astype(bool)]
    if np.any(np.ptp(support, axis=0) < np.array([w, h]) * .31):
        return None
    a, b = affine[0, :2]
    if not .87 <= np.hypot(a, b) <= 1.15 or abs(b) > .10:
        return None
    corners = np.array([[x, y, 1], [x, v, 1], [u, y, 1], [u, v, 1]]) @ affine.T
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    th, tw = target.shape
    return [round(float(n), 2) for n in np.clip([*lo, *hi], [0, 0, 0, 0], [tw, th, tw, th])]


def propose(clip, cases, output, linear_iou_min):
    if not cases:
        return {'counts': {}, 'eligible': []}
    frames = sorted({i for case in cases for i in range(case['left'], case['right'] + 1)})
    numbers = {i: n for n, i in enumerate(frames, 1)}
    accepted = []
    counts = Counter(cases=len(cases))
    with tempfile.TemporaryDirectory() as directory:
        cache = Path(directory)
        extract_frames(clip, frames, cache)
        for case in cases:
            left, right = case['left'], case['right']
            a, b = [r['xyxy'] for r in case['anchors']]
            # Crop a common window, preserving camera coordinates across the gap.
            x = max(0, int(min(a[0], b[0])) - 48)
            y = max(0, int(min(a[1], b[1])) - 48)
            u = int(max(a[2], b[2])) + 49
            v = int(max(a[3], b[3])) + 49
            offset = (x, y, x, y)
            images = {i: cv2.imread(str(cache / f'{numbers[i]:04d}.jpg'),
                                    cv2.IMREAD_GRAYSCALE)[y:v, x:u].copy()
                      for i in range(left, right + 1)}
            a_local, b_local = ([k - o for k, o in zip(box, offset)] for box in (a, b))
            a_to_b = propagate(images[left], images[right], a_local)
            b_to_a = propagate(images[right], images[left], b_local)
            if (a_to_b is None or b_to_a is None or iou(a_to_b, b_local) < .79
                    or iou(b_to_a, a_local) < .79):
                continue
            counts['anchors_agree'] += 1
            patches = []
            for row in case['observations']:
                i = row['frame']
                forward = propagate(images[left], images[i], a_local)
                backward = propagate(images[right], images[i], b_local)
                if forward is None or backward is None or iou(forward, backward) < .81:
                    counts['bidirectional_frame_failures'] += 1
                    continue
                box = [round((m + n) / 2 + o, 2) for m, n, o in zip(forward, backward, offset)]
                linear_iou = iou(row['predicted'], box)
                if linear_iou < linear_iou_min:
                    counts['linear_frame_failures'] += 1
                    continue
                patches.append({**row, 'chosen': {'xyxy': box},
                                'flow_iou': round(iou(forward, backward), 4),
                                'linear_iou': round(linear_iou, 4),
                                'evidence': 'flow'})
            if patches:
                accepted.append({**case, 'observations': patches})
                counts['corroborated_frames'] += len(patches)
                counts['linear_consistent_frames'] += sum(row['linear_iou'] >= .82 for row in patches)
        render_panels(cache, numbers, accepted, output, clip['video_id'])
    counts['corroborated_cases'] = len(accepted)
    print(clip['video_id'], dict(counts), flush=True)
    return {'counts': dict(counts), 'eligible': accepted}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=40)
    parser.add_argument('--linear-iou-min', type=float, default=.82,
                        help='Minimum IoU with linear interpolation; set 0 to review flow-only candidates.')
    args = parser.parse_args()
    gaps = json.loads((REVIEW / f'observation_gaps_v{args.version}.json').read_text(encoding='utf-8'))
    output = REVIEW / f'observation_flow_review_v{args.version}'
    output.mkdir(exist_ok=True)
    clips = read_csv(PROJECT / 'data/manifest.csv')
    cv2.setNumThreads(2)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {clip['video_id']: pool.submit(propose, clip, gaps[clip['video_id']]['image_candidates'],
                                               output, args.linear_iou_min)
                for clip in clips}
        report = {video: job.result() for video, job in jobs.items()}
    assert set(report) == set(gaps)
    (output / 'audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
