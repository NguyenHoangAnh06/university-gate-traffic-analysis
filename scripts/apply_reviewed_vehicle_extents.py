"""Apply motion-supported extents that match the reviewed source pixels."""
import csv
import json
from collections import Counter

from audit_vehicle_observation_gaps import ROOT, trajectory


SOURCE = ROOT / 'botsort_by_class_60_repaired_v41'
TARGET = ROOT / 'botsort_by_class_60_repaired_v42'
CONFIRMED = {
    'huce_002': {(1227, 22591): True, (1311, 23395): True},
    'neu_001': {(10, 73): True, (1081, 45889): False, (1502, 65749): True},
    'neu_003': {(958, 42775): True},
    'vutm_001': {(1738, 50311): False},
}


def rewrite(path, cases, dimensions):
    width, height = dimensions
    selection = CONFIRMED.get(path.stem, {})
    edits = {case['frame']: case for case in cases if (case['frame'], case['track_id']) in selection}
    assert len(edits) == len(selection)
    window = {}
    seen = set()
    with path.open(encoding='utf-8') as stream:
        required = {i for f in edits for i in range(f - 2, f + 3)}
        for i, line in enumerate(stream):
            if i in required:
                window[i] = {r['track_id']: r for r in json.loads(line)['detections']
                             if r.get('track_id') is not None}

    partial = TARGET / path.with_suffix('.partial').name
    changes = []
    counts = Counter()
    with path.open(encoding='utf-8') as source, partial.open('w', encoding='utf-8') as output:
        for i, line in enumerate(source):
            case = edits.get(i)
            frame = json.loads(line)
            assert i == int(frame['canonical_frame_index'])
            rows = frame['detections']
            counts.update(frames=1, boxes=len(rows))
            if case:
                track = case['track_id']
                key = (i, track)
                assert key not in seen
                seen.add(key)
                tracks = {f: window[f][track] for f in range(i - 2, i + 3)}
                box = trajectory(tracks, i - 1, i + 1)[i]
                assert box == case['predicted'] and tracks[i] == case['old']
                assert 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height
                [j] = [j for j, row in enumerate(rows) if row.get('track_id') == track]
                before = rows[j]
                after = {**before, 'xyxy': box, 'box_repair': 'reviewed_temporal_extent'}
                if selection[key]:
                    after['occluded_candidate'] = True
                    counts['partial_occlusion'] += 1
                rows[j] = after
                changes.append({'frame': i, 'before': before, 'after': after})
                counts['extent_repaired'] += 1
                line = json.dumps(frame, separators=(',', ':')) + '\n'
            output.write(line)
    assert seen == set(selection)
    partial.replace(TARGET / path.name)
    return counts, {'counts': dict(counts), 'changes': changes}


def main():
    cases = ROOT / 'gap_redetection_review' / 'isolated_jitter_v40.json'
    audit = json.loads(cases.read_text(encoding='utf-8'))
    with (ROOT.parents[1] / 'data/manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        dims = {r['video_id']: (int(r['width']), int(r['height'])) for r in csv.DictReader(stream)}
    paths = sorted(SOURCE.glob('*.jsonl'))
    assert len(paths) == 13 and set(audit) == set(dims)
    TARGET.mkdir(exist_ok=True)
    reports = {}
    total = Counter()
    for path in paths:
        counts, reports[path.stem] = rewrite(path, audit[path.stem]['outliers'], dims[path.stem])
        total.update(counts)
    assert total == {'frames': 26667, 'boxes': 2176261, 'extent_repaired': 7, 'partial_occlusion': 5}
    (TARGET / 'audit.json').write_text(
        json.dumps({'counts': dict(total), 'videos': reports}, indent=2), encoding='utf-8')
    print(dict(total), flush=True)


if __name__ == '__main__':
    main()
