"""Find vehicle tracks with repeated overlap, including across different classes."""
import argparse
import json
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / 'review/tracker_all13'


def overlap(boxes, anchors):
    size = np.maximum(np.minimum(boxes[:, 2:], anchors[:, 2:]) -
                      np.maximum(boxes[:, :2], anchors[:, :2]), 0)
    shared = np.prod(size, axis=1)
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    anchor_area = np.prod(anchors[:, 2:] - anchors[:, :2], axis=1)
    return shared / np.maximum(areas + anchor_area - shared, 1e-9), shared


def audit(path, fragments=False, same_class=False, two_wheelers=False):
    tracks = defaultdict(dict)
    classes = {}
    allowed = {'motorcycle', 'bicycle'} if two_wheelers else {'car', 'truck', 'bus'}
    with path.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            frame = json.loads(line)
            assert int(frame['canonical_frame_index']) == i
            for row in frame['detections']:
                track = row.get('track_id')
                if track is None or row['class'] not in allowed:
                    continue
                assert i not in tracks[track]
                assert classes.setdefault(track, row['class']) == row['class']
                tracks[track][i] = row

    references = sorted(
        (next(iter(rows)), next(reversed(rows)), track, rows) for track, rows in tracks.items()
        if (fragments or classes[track] == 'car') and len(rows) >= 20
    )
    starts = [reference[0] for reference in references]

    candidates = []
    for track, rows in tracks.items():
        if (not fragments and classes[track] == 'car') or len(rows) < (3 if fragments else 9):
            continue
        first, last = next(iter(rows)), next(reversed(rows))
        for _, reference_last, reference_id, anchors in references[:bisect_right(starts, last)]:
            if reference_last < first:
                continue
            if track == reference_id or (classes[track] == classes[reference_id]) != same_class:
                continue
            if fragments and (len(rows), track) > (len(anchors), reference_id):
                continue
            common = sorted(rows.keys() & anchors.keys())
            if len(common) < (3 if fragments else 8):
                continue
            frames = np.array(common)
            boxes = np.array([rows[i]['xyxy'] for i in common])
            car_boxes = np.array([anchors[i]['xyxy'] for i in common])
            areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
            iou, shared = overlap(boxes, car_boxes)
            covered = shared / np.maximum(areas, 1e-9)
            matched = frames[iou >= .85].tolist()
            if fragments:
                if len(matched) < 3 or len(matched) != len(common):
                    continue
                if same_class and np.median(iou) < .92:
                    continue
                if len(matched) / len(rows) < .55 and np.median(iou) < .95:
                    continue
                near = [matched[0], matched[len(matched) // 2], matched[-1]]
                candidates.append({
                    'suspect_id': track,
                    'suspect_class': classes[track],
                    'reference_id': reference_id,
                    'reference_class': classes[reference_id],
                    'near_frames': matched,
                    'suspect_first': min(rows),
                    'suspect_last': max(rows),
                    'suspect_observations': len(rows),
                    'reference_first': min(anchors),
                    'reference_last': max(anchors),
                    'samples': [
                        {'frame': i, 'suspect': rows[i], 'reference': anchors[i]}
                        for i in sorted(set(near))
                    ],
                })
                continue
            if len(matched) < 4 or matched[-1] - matched[0] < 3:
                continue
            far = frames[(iou <= .10) & (covered <= .25)]
            far = far[(far < matched[0]) | (far > matched[-1])]
            if len(far) < 4:
                continue
            near_samples = [matched[0], matched[len(matched) // 2], matched[-1]]
            far_samples = [int(far[0]), int(far[len(far) // 2]), int(far[-1])]
            candidates.append({
                'suspect_id': track,
                'suspect_class': classes[track],
                'car_id': reference_id,
                'near_frames': matched,
                'far_frames': far.tolist(),
                'samples': [
                    {'frame': i, 'suspect': rows[i], 'car': anchors[i]}
                    for i in sorted(set(near_samples + far_samples))
                ],
            })
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=29)
    parser.add_argument('--video', action='append')
    parser.add_argument('--fragments', action='store_true')
    parser.add_argument('--same-class', action='store_true')
    parser.add_argument('--two-wheelers', action='store_true')
    args = parser.parse_args()
    if args.same_class and not args.fragments:
        parser.error('--same-class requires --fragments')
    if args.two_wheelers and not args.fragments:
        parser.error('--two-wheelers requires --fragments')
    source = ROOT / f'botsort_by_class_60_repaired_v{args.version}'
    report = {}
    paths = sorted(source.glob('*.jsonl'))
    assert len(paths) == 13
    for path in paths:
        if not args.video or path.stem in args.video:
            report[path.stem] = audit(path, args.fragments, args.same_class, args.two_wheelers)
            print(path.stem, len(report[path.stem]), flush=True)
    if args.video:
        assert set(report) == set(args.video)
    target = ROOT / 'vehicle_label_conflicts'
    suffix = '_' + '_'.join(args.video) if args.video else ''
    kind = 'vehicle_fragments' if args.fragments else 'parked_vehicle_switches'
    if args.same_class:
        kind += '_same_class'
    if args.two_wheelers:
        kind += '_two_wheelers'
    output = target / f'{kind}_v{args.version}{suffix}.json'
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
