from pathlib import Path
import json
from collections import defaultdict
import copy

ROOT = Path(__file__).resolve().parents[1] / 'review' / 'tracker_all13'
SOURCE = ROOT / 'botsort_by_class_60_repaired_v182'
OUTPUT = ROOT / 'botsort_by_class_60_repaired_v184'
STAGING = ROOT / 'botsort_by_class_60_repaired_v184.partial'
REVIEW_ROOT = ROOT / 'gap_redetection_review'
BATCH = REVIEW_ROOT / 'short_track_noise_review_v183_batch1'
DECISION_FILE = REVIEW_ROOT / 'short_track_noise_decision_v184.json'

ROW_SPECS = [
    {
        'video': 'ptit_001', 'frame': 719, 'class': 'car', 'track_id': 2876,
        'xyxy': [345.2, 414.1, 360.3, 430.1], 'conf': 0.3577,
        'reason': 'Car-class box is fully nested inside the same-frame moving bus ID57; retain the bus box.',
    },
    {
        'video': 'ptit_001', 'frame': 753, 'class': 'car', 'track_id': 2876,
        'xyxy': [345.4, 415.9, 361.0, 431.9], 'conf': 0.3594,
        'reason': 'Car-class box is fully nested inside the same-frame moving bus ID57; retain the bus box.',
    },
]
VERDICTS = {
    1: ('HOLD', 'Tiny edge-side person-like box; insufficient evidence to separate a road user from background.'),
    2: ('HOLD', 'Motorcycle hypothesis is clipped by the top image edge; a real road user remains possible.'),
    3: ('KEEP', 'A person is visible in roadside traffic in both adjacent frames.'),
    4: ('KEEP', 'A small distant upright road user is visible in adjacent frames.'),
    5: ('HOLD', 'A two-wheeler is present in dense traffic, but the singleton class/box is not fully clear.'),
    6: ('KEEP', 'A person/rider head and torso are visible in the crowded roadside scene.'),
    7: ('HOLD', 'Night glare and overlap obscure the singleton person hypothesis.'),
    8: ('KEEP', 'A human-sized road user is visible among the vehicles.'),
    9: ('KEEP', 'The box covers a seated scooter rider/person at the frame start.'),
    10: ('KEEP', 'The box follows a pedestrian beside the gatehouse across three frames.'),
    11: ('HOLD', 'Nighttime object is partly hidden by the tree and people; a real rider/vehicle cannot be ruled out.'),
    12: ('DELETE', 'Two car-class boxes are nested inside moving bus ID57 at f719 and f753; remove the duplicate car rows only.'),
    13: ('KEEP', 'A person is visible within the crossing/traffic group.'),
    14: ('KEEP', 'A person/rider is visible beside the scooter.'),
    15: ('HOLD', 'Horizontal object behind foliage and booth roof may be a partly occluded parked car.'),
    16: ('KEEP', 'A pedestrian is visible standing/walking beside the white car.'),
    17: ('HOLD', 'A bicycle-like object is partly occluded at night; class/object remains uncertain.'),
    18: ('HOLD', 'The box covers a nearly stationary flowerbed ROI, but a parked bicycle frame may be partly behind the flowers.'),
    19: ('HOLD', 'A cart/trailer-like object shifts behind the post; whether it is an in-scope truck or a sidewalk fixture is unresolved.'),
    20: ('KEEP', 'A white minibus moves behind the gatehouse; its box changes with occlusion.'),
}

def exact_matches(record, spec):
    return [i for i, row in enumerate(record['detections'])
            if row.get('class') == spec['class']
            and row.get('track_id') == spec['track_id']
            and row.get('xyxy') == spec['xyxy']
            and row.get('conf') == spec['conf']]

def candidate_outcomes():
    path = BATCH / 'review_candidates.json'
    candidates = json.loads(path.read_text(encoding='utf-8'))
    by_index = {int(row['review_index']): row for row in candidates}
    if len(by_index) != 20 or set(by_index) != set(VERDICTS):
        raise AssertionError('V183 candidate list is not the reviewed 20-track batch')
    outcomes = []
    for index, row in sorted(by_index.items()):
        verdict, evidence = VERDICTS[index]
        row['verdict'] = verdict
        row['evidence'] = evidence
        outcomes.append({
            'review_index': index, 'video': row['video'], 'class': row['class'],
            'track_id': row['track_id'], 'frames': row['frames'],
            'verdict': verdict, 'evidence': evidence,
        })
    return path, candidates, outcomes

def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError('V184 output/staging already exists; refusing to overwrite')
    files = sorted(SOURCE.glob('*.jsonl'))
    if len(files) != 13:
        raise AssertionError(f'Expected 13 source videos, found {len(files)}')
    integrity = json.loads((SOURCE / 'integrity_audit.json').read_text(encoding='utf-8'))
    if integrity.get('status') != 'passed' or integrity.get('version') != 182:
        raise AssertionError('V182 integrity audit is not passed')
    source_audit = json.loads((SOURCE / 'audit.json').read_text(encoding='utf-8'))
    expected_frames, expected_boxes = int(source_audit['frames']), int(source_audit['output_boxes'])
    if (expected_frames, expected_boxes) != (26667, 2163842):
        raise AssertionError(f'Unexpected V182 totals: {(expected_frames, expected_boxes)}')

    operations = defaultdict(list)
    for spec in ROW_SPECS:
        found = False
        with (SOURCE / f"{spec['video']}.jsonl").open(encoding='utf-8') as stream:
            for frame, line in enumerate(stream):
                if frame == spec['frame']:
                    record = json.loads(line)
                    if int(record.get('canonical_frame_index', -1)) != frame:
                        raise AssertionError(f"Noncanonical frame {spec['video']}:{frame}")
                    matches = exact_matches(record, spec)
                    if len(matches) != 1:
                        raise AssertionError(f"Expected one exact reviewed row at {spec['video']}:{frame}, got {len(matches)}")
                    operations[(spec['video'], frame)].append(spec)
                    found = True
                    break
        if not found:
            raise AssertionError(f"Source frame missing: {spec['video']}:{spec['frame']}")
    if sum(map(len, operations.values())) != 2 or len(operations) != 2:
        raise AssertionError('Expected two exact car duplicate rows in two frames')

    STAGING.mkdir()
    frames = before = after = removed = 0
    changed = set()
    try:
        for src_path in files:
            video = src_path.stem
            with src_path.open(encoding='utf-8') as src, (STAGING / src_path.name).open('w', encoding='utf-8', newline='\n') as dst:
                for frame, line in enumerate(src):
                    record = json.loads(line)
                    if int(record.get('canonical_frame_index', -1)) != frame:
                        raise AssertionError(f'Noncanonical frame {video}:{frame}')
                    before += len(record['detections'])
                    for spec in operations.get((video, frame), []):
                        matches = exact_matches(record, spec)
                        if len(matches) != 1:
                            raise AssertionError(f'Exact row missing/ambiguous: {video}:{frame}:{spec}')
                        record['detections'].pop(matches[0])
                        removed += 1
                        changed.add((video, frame))
                    after += len(record['detections'])
                    frames += 1
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')

        if (frames, before, removed, after, len(changed)) != (expected_frames, expected_boxes, 2, expected_boxes - 2, 2):
            raise AssertionError('V184 totals differ from exact reviewed manifest')

        checked = checked_boxes = 0
        for src_path in files:
            video = src_path.stem
            with src_path.open(encoding='utf-8') as src, (STAGING / src_path.name).open(encoding='utf-8') as out:
                for frame, (a, b) in enumerate(zip(src, out)):
                    expected = json.loads(a)
                    for spec in operations.get((video, frame), []):
                        matches = exact_matches(expected, spec)
                        if len(matches) != 1:
                            raise AssertionError(f'Independent reconstruction missing row: {video}:{frame}')
                        expected['detections'].pop(matches[0])
                    actual = json.loads(b)
                    if expected != actual:
                        raise AssertionError(f'Unapproved change at {video}:{frame}')
                    checked += 1
                    checked_boxes += len(actual['detections'])
                if src.readline() or out.readline():
                    raise AssertionError(f'Frame count changed for {video}')
        if (checked, checked_boxes) != (frames, after):
            raise AssertionError('Independent reconstruction totals differ')

        audit = {
            'status': 'passed', 'version': 184, 'parent_version': 182,
            'videos': len(files), 'frames': frames, 'input_boxes': before,
            'output_boxes': after, 'removed_boxes': removed,
            'changed_video_frame_pairs': len(changed),
            'checks': [
                'only the two exact reviewed car-class duplicates inside bus ID57 were removed',
                'all 13 videos and 26,667 canonical frames were retained',
                'all other detections and frame metadata match V182',
                'independent reconstruction from V182 and exact manifest passed',
            ],
        }
        (STAGING / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        (STAGING / 'integrity_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        candidate_path, candidates, outcomes = candidate_outcomes()
        decision = {
            'source_version': 182, 'target_version': 184,
            'review_batch': 'short_track_noise_review_v183_batch1',
            'method': 'Ranked and visually reviewed 20 previously unreviewed 1-5-row tracklets using source frames, enlarged crops and temporal context. Reviewers differed on PTIT001 car ID2876; direct frame-by-frame inspection confirmed both rows are nested inside moving bus ID57. Disputed fixed-background/parked-object cases remain unchanged.',
            'reviewed_short_tracks_count': 20,
            'reviewed_candidates': outcomes,
            'reviewed_suppressions': [
                {'video': s['video'], 'frame': s['frame'], 'class': s['class'], 'track_id': s['track_id'], 'exact_xyxy': s['xyxy'], 'exact_conf': s['conf'], 'reason': s['reason']}
                for s in ROW_SPECS
            ],
            'expected_frame_count': expected_frames,
            'expected_input_box_count': expected_boxes,
            'expected_removed_rows': 2,
            'expected_output_box_count': expected_boxes - 2,
            'expected_changed_video_frame_pairs': 2,
            'integrity_audit': audit,
        }
        STAGING.rename(OUTPUT)
        candidate_path.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding='utf-8')
        (BATCH / 'review_outcomes.json').write_text(json.dumps({'version': 183, 'outcomes': outcomes}, ensure_ascii=False, indent=2), encoding='utf-8')
        (BATCH / 'review_notes.md').write_text(
            '# V183 short-track review\n\n'
            'Reviewed 20 new 1-5-row tracklets with three visual passes and adjacent-frame checks. Removed only two PTIT001 car-class rows nested inside the same moving bus ID57 at f719 and f753. Other singletons/short tracks were kept or held when the object could be real or class/background ambiguity remained.\n\n'
            'NEU001 truck ID478 is held because the partially occluded cart-like object changes position; its in-scope vehicle class is unresolved. HUST002 car ID452 and VUTM002 bicycle ID1337 are held due competing vehicle/parked-object interpretations.\n',
            encoding='utf-8',
        )
        DECISION_FILE.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps({'status': 'passed', 'output': str(OUTPUT), **audit}, ensure_ascii=False, indent=2))
    except Exception:
        raise

if __name__ == '__main__':
    main()
