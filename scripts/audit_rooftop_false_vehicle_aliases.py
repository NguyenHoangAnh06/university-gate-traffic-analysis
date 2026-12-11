"""Find detections matching the reviewed rooftop plant in HUCE_001."""
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from audit_vehicle_observation_gaps import ROOT
from redetect_vehicle_observation_gaps import PROJECT, REVIEW, extract_frames, read_csv
from resolve_vutm_bus_identity_switches import iou


VIDEO = 'huce_001'
SOURCE = ROOT / 'botsort_by_class_60_repaired_v49' / f'{VIDEO}.jsonl'
SEEDS = {395, 9949, 545, 13951, 1139, 25507}


def find_aliases():
    tracks = defaultdict(list)
    with SOURCE.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            frame = json.loads(line)
            assert i == int(frame['canonical_frame_index'])
            for j, row in enumerate(frame['detections']):
                if row['class'] in {'motorcycle', 'bicycle'}:
                    tracks[row.get('track_id')].append({'frame': i, 'index': j, 'box': row})
    assert SEEDS <= tracks.keys()
    templates = [r['box']['xyxy'] for track in SEEDS for r in tracks[track]]
    records = {}
    for track, rows in tracks.items():
        threshold = .82 if track is None else .75
        hits = []
        for row in rows:
            box = row['box']['xyxy']
            if box[0] >= 100 or box[1] < 600 or box[3] > 800:
                continue
            score = max(iou(box, ref) for ref in templates)
            if score >= threshold:
                hits.append({**row, 'iou': round(score, 4)})
        if hits:
            records[str(track)] = {'size': len(rows), 'matches': hits}
    return records


def render(records, output):
    clip = next(clip for clip in read_csv(PROJECT / 'data/manifest.csv') if clip['video_id'] == VIDEO)
    samples = []
    for track, record in records.items():
        rows = record['matches']
        count = 12 if track == 'None' else 3
        for j in sorted(set(round(n*(len(rows)-1)/(count-1)) for n in range(count))):
            samples.append(rows[j])
    indexes = sorted({row['frame'] for row in samples})
    numbers = {i: k for k, i in enumerate(indexes, 1)}
    panels = []
    with tempfile.TemporaryDirectory() as directory:
        cache = Path(directory)
        extract_frames(clip, indexes, cache)
        for row in samples:
            i = row['frame']
            im = cv2.imread(str(cache / f'{numbers[i]:04d}.jpg'))
            x, y, u, v = map(round, row['box']['xyxy'])
            cv2.rectangle(im, (x, y), (u, v), (0, 240, 255), 2)
            crop = im[max(0, y-65):v+70, max(0, x-65):u+120]
            panel = cv2.resize(crop, (252, 169))
            text = f"{i} / {row['box'].get('track_id')} / {row['iou']:.2f}"
            cv2.putText(panel, text, (5, 16), 0, .46, (0, 0, 0), 3)
            cv2.putText(panel, text, (5, 16), 0, .46, (255, 255, 255), 1)
            panels.append(panel)
    for k in range(0, len(panels), 16):
        page = panels[k:k+16]
        page.extend([np.zeros_like(page[0])] * (-len(page) % 4))
        assert cv2.imwrite(str(output / f'rooftop_aliases_{k//16+1}.jpg'),
                           np.vstack([np.hstack(page[j:j+4]) for j in range(0, len(page), 4)]))


def main():
    output = REVIEW / 'rooftop_alias_review_v49'
    output.mkdir(exist_ok=True)
    records = find_aliases()
    render(records, output)
    (output / 'audit.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    print([(key, len(rows['matches']), rows['size']) for key, rows in records.items()], flush=True)


if __name__ == '__main__':
    main()
