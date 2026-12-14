"""Use two crop sizes to verify candidate gaps on exact sampled video frames."""
import argparse
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO, YOLOE

from audit_vehicle_observation_gaps import ROOT
from cvat_import_full_video_prelabels import read_csv
from resolve_vutm_bus_identity_switches import iou


PROJECT = ROOT.parents[1]
REVIEW = ROOT / 'gap_redetection_review'
CLASSES = {'car': 2, 'motorcycle': 3, 'bus': 5, 'truck': 7}


def create_crop(image, expected, context):
    x, y, u, v = expected
    margin = max(context[0], int(max(u - x, v - y) * context[1]))
    x0 = max(0, int(x) - margin)
    y0 = max(0, int(y) - margin)
    crop = image[y0:int(v) + margin, x0:int(u) + margin]
    return crop, x0, y0


def select_detection(result, offset, target, wanted, minimum_confidence):
    x, y = offset
    matches = []
    for box, confidence, category in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                                         result.boxes.cls.tolist()):
        xyxy = [round(a + origin, 2) for a, origin in zip(box, (x, y, x, y))]
        matches.append((iou(target, xyxy), confidence, int(category), xyxy))
    matches.sort(reverse=True)
    if not matches:
        return None
    score, confidence, category, xyxy = matches[0]
    alternative = matches[1][0] if len(matches) > 1 else 0
    if category != wanted or score < .61 or confidence < minimum_confidence or score - alternative < .17:
        return None
    return {'xyxy': xyxy, 'conf': round(confidence, 4), 'motion_iou': round(score, 4)}


def make_panels(cache, numbers, cases):
    panels = []
    for case in cases:
        observations = case['observations']
        required = [(case['left'], case['anchors'][0]['xyxy'], 'before')]
        required += [(r['frame'], r['chosen']['xyxy'], 'model') for r in observations]
        required.append((case['right'], case['anchors'][1]['xyxy'], 'after'))
        columns = []
        for i, box, source in required:
            image = cv2.imread(str(cache / f'{numbers[i]:04d}.jpg'))
            assert image is not None
            crop, x, y = create_crop(image, box, (27, .6))
            crop = crop.copy()
            a, b, c, d = [round(z - origin) for z, origin in zip(box, (x, y, x, y))]
            color = (50, 230, 255) if source == 'model' else (30, 230, 30)
            cv2.rectangle(crop, (a, b), (c, d), color, 1)
            crop = cv2.resize(crop, (210, 138))
            title = f'{i} {source} | {case["class"]} {case["track_id"]}'
            cv2.putText(crop, title, (5, 18), 0, .42, (0, 0, 0), 3)
            cv2.putText(crop, title, (5, 18), 0, .42, (255, 255, 255), 1)
            columns.append(crop)
        columns.extend([np.zeros_like(columns[0])] * (7 - len(columns)))
        panels.append(np.hstack(columns))
    return panels


def frame_expression(indexes):
    runs = []
    for i in indexes:
        if runs and runs[-1][1] == i - 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    terms = [f'eq(n,{a})' if a == b else f'between(n,{a},{b})' for a, b in runs]
    while len(terms) > 1:
        terms = [f'max({a},{b})' for a, b in zip(terms[::2], terms[1::2])] + (
            terms[-1:] if len(terms) % 2 else [])
    return terms[0]


def extract_frames(clip, indexes, cache):
    select = frame_expression(indexes)
    filters = ['fps=10:round=up:start_time=0', f"select='{select}'"]
    if clip['hdr_flag'].lower() == 'true':
        filters.extend(['zscale=t=linear:npl=100', 'tonemap=tonemap=hable',
                        'zscale=t=bt709:p=bt709:m=bt709:r=tv'])
    subprocess.run([
        'ffmpeg', '-y', '-loglevel', 'error', '-hwaccel', 'cuda',
        '-i', str(PROJECT.parent / clip['source_path']), '-vf', ','.join(filters),
        '-fps_mode', 'passthrough', '-frames:v', str(len(indexes)), str(cache / '%04d.jpg'),
    ], check=True)
    assert len(list(cache.glob('*.jpg'))) == len(indexes)


def render_panels(cache, numbers, cases, output, video):
    panels = make_panels(cache, numbers, cases)
    for start in range(0, len(panels), 9):
        page = np.vstack(panels[start:start + 9])
        assert cv2.imwrite(str(output / f'{video}_{start // 9 + 1}.jpg'), page)


def evaluate(model, class_ids, clip, candidates, output, prompt_model):
    if not candidates:
        return [], Counter()
    indexes = sorted({r['frame'] for case in candidates for r in case['observations']}
                     | {case[side] for case in candidates for side in ('left', 'right')})
    numbers = {i: n for n, i in enumerate(indexes, 1)}
    trials = [(c, o) for c in candidates for o in c['observations']]
    counts = Counter(candidates=len(candidates), observations=len(trials))
    with tempfile.TemporaryDirectory() as directory:
        cache = Path(directory)
        extract_frames(clip, indexes, cache)
        for start in range(0, len(trials), 2):
            batch = trials[start:start + 2]
            crops = []
            for _, row in batch:
                image = cv2.imread(str(cache / f'{numbers[row["frame"]]:04d}.jpg'))
                assert image is not None
                crops.extend(create_crop(image, row['predicted'], context)
                             for context in ((54, .85), (98, 1.7)))
            results = model.predict([crop[0] for crop in crops], imgsz=704, conf=.13 if prompt_model else .17,
                                    classes=list(class_ids.values()), device=0, quantize=16,
                                    verbose=False, rect=False)
            assert len(results) == 2 * len(batch)
            for n, (case, row) in enumerate(batch):
                pair = [select_detection(results[k], crops[k][1:], row['predicted'],
                                         class_ids[case['class']], .27 if prompt_model else .39)
                        for k in (n * 2, n * 2 + 1)]
                row['crop_matches'] = pair
                if not all(pair):
                    continue
                agreement = iou(pair[0]['xyxy'], pair[1]['xyxy'])
                if agreement >= .72 and max(r['conf'] for r in pair) >= (.41 if prompt_model else .53):
                    row['chosen'] = max(pair, key=lambda r: r['motion_iou'])
                    row['crop_iou'] = round(agreement, 4)
                    counts['corroborated_frames'] += 1
        accepted = [c for c in candidates if all('chosen' in o for o in c['observations'])]
        counts['corroborated_gaps'] = len(accepted)
        counts['eligible_frames'] = sum(len(c['observations']) for c in accepted)
        render_panels(cache, numbers, accepted, output, clip['video_id'])
    return accepted, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=40)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--prompt-model', action='store_true')
    args = parser.parse_args()
    input_file = REVIEW / f'observation_gaps_v{args.version}.json'
    audit = json.loads(input_file.read_text(encoding='utf-8'))
    class_ids = CLASSES
    output = REVIEW / f'observation_model_review_v{args.version}'
    if args.prompt_model:
        prompts = [*CLASSES, 'bicycle', 'person']
        class_ids = {label: prompts.index(label) for label in CLASSES}
        model = YOLOE(str(PROJECT.parent / 'yoloe-26x-seg.pt'))
        model.set_classes(prompts)
        output = REVIEW / f'observation_prompt_review_v{args.version}'
    else:
        model = YOLO(str(PROJECT.parent / 'yolo26x.pt'))
    output.mkdir(exist_ok=True)
    partial = output / 'audit.partial'
    records = json.loads(partial.read_text(encoding='utf-8')) if args.resume else {}
    assert set(records) <= set(audit)
    for clip in read_csv(PROJECT / 'data/manifest.csv'):
        video = clip['video_id']
        if video in records:
            continue
        candidates = audit[video]['image_candidates']
        accepted, counts = evaluate(model, class_ids, clip, candidates, output, args.prompt_model)
        records[video] = {'counts': dict(counts), 'eligible': accepted, 'trials': candidates}
        partial.write_text(
            json.dumps(records, separators=(',', ':')), encoding='utf-8')
        print(video, dict(counts), flush=True)
    assert set(audit) == set(records)
    partial.replace(output / 'audit.json')


if __name__ == '__main__':
    main()
