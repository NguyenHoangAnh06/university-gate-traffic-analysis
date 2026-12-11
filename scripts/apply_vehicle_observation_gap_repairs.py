"""Recover missing vehicle IDs and apply visually reviewed redetections."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict

from audit_vehicle_observation_gaps import LARGE, ROOT, coverage, matching_rows
from resolve_vutm_bus_identity_switches import iou


REVIEW = ROOT / 'gap_redetection_review'


def repair_video(path, assignments, accepted, dimensions, target):
    width, height = dimensions
    links = defaultdict(dict)
    additions = defaultdict(list)
    anchors = defaultdict(dict)
    for cases, plans in ((assignments, links), (accepted, additions)):
        for case in cases:
            track = case['track_id']
            anchors[case['left']][track] = case['anchors'][0]
            anchors[case['right']][track] = case['anchors'][1]
            for row in case['observations']:
                label = case['class']
                i = row['frame']
                assert case['left'] < i < case['right']
                if plans is links:
                    j = row['match']['index']
                    assert j not in plans[i]
                    plans[i][j] = {'track': track, 'class': label, 'box': row['match']['box']}
                else:
                    chosen = row['chosen']
                    proposal = {'class': label, 'raw_label': label, 'track_id': track,
                                'xyxy': chosen['xyxy']}
                    if row.get('occluded_candidate'):
                        proposal['occluded_candidate'] = True
                    x, y, u, v = proposal['xyxy']
                    if min(x, y, width - u, height - v) <= .5:
                        proposal['truncated_candidate'] = True
                    evidence = row.get('evidence', 'detector')
                    if evidence in {'flow', 'template'}:
                        proposal.update(conf=min(a['conf'] for a in case['anchors']),
                                        confidence_source='neighboring_detector_boxes',
                                        track_repair=('reviewed_bidirectional_optical_flow'
                                                      if evidence == 'flow'
                                                      else 'reviewed_bidirectional_template'))
                    else:
                        proposal.update(conf=chosen['conf'], track_repair=(
                            'prompt_model_gap_redetection' if evidence == 'prompt'
                            else 'two_crop_gap_redetection'))
                    plans[i].append(proposal)

    counts = Counter()
    by_class = Counter()
    changes = []
    labels = {}
    tmp = target / path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as source, tmp.open('w', encoding='utf-8') as output:
        for i, line in enumerate(source):
            frame = json.loads(line)
            assert int(frame['canonical_frame_index']) == i
            rows = frame['detections']
            ids = {r['track_id']: r for r in rows if r.get('track_id') is not None}
            for track, anchor in anchors.get(i, {}).items():
                assert ids[track] == anchor
            link = links.get(i, {})
            new = additions.get(i, [])
            counts.update(frames=1, boxes_before=len(rows))
            for j, plan in link.items():
                assert rows[j] == plan['box'] and rows[j].get('track_id') is None
                assert rows[j]['class'] == plan['class'] and plan['track'] not in ids
                rows[j] = {**rows[j], 'track_id': plan['track'],
                           'track_repair': 'short_gap_reassigned'}
                changes.append({'frame': i, 'action': 'attach_id', 'box': rows[j]})
                counts['attach_id'] += 1
                by_class[rows[j]['class']] += 1
            for row in new:
                label = row['class']
                box = row['xyxy']
                x, y, u, v = box
                assert 0 <= x < u <= width and 0 <= y < v <= height and math.isfinite(row['conf'])
                state, _ = matching_rows(box, label, enumerate(rows))
                # The pixels can shift the final box away from the motion estimate.
                # Recheck for nearby boxes using the actual detector coordinates.
                if state != 'no_detection' or any(
                    other is not row and iou(box, other['xyxy']) >= .25 for other in new
                ) or any(
                    r['class'] in LARGE and r['class'] != label and coverage(box, r['xyxy']) >= .40
                    for r in rows
                ):
                    counts['blocked_by_final_overlap'] += 1
                    continue
                rows.append(row)
                changes.append({'frame': i, 'action': 'redetect', 'box': row})
                counts['redetect'] += 1
                by_class[label] += 1
            seen = set()
            for row in rows:
                track = row.get('track_id')
                if track is not None:
                    assert track not in seen and labels.setdefault(track, row['class']) == row['class']
                    seen.add(track)
            counts['boxes_after'] += len(rows)
            if link or new:
                line = json.dumps(frame, separators=(',', ':')) + '\n'
            output.write(line)
    tmp.replace(target / path.name)
    return counts, {'counts': dict(counts), 'classes': dict(by_class), 'changes': changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--followup', action='store_true')
    args = parser.parse_args()
    source_version, output_version = (42, 43) if args.followup else (40, 41)
    source = ROOT / f'botsort_by_class_60_repaired_v{source_version}'
    target = ROOT / f'botsort_by_class_60_repaired_v{output_version}'
    candidates_by_source = ('prompt', 'flow') if args.followup else ('model',)
    report = json.loads((REVIEW / 'observation_gaps_v40.json').read_text(encoding='utf-8'))
    reviewed = defaultdict(dict)
    for method in candidates_by_source:
        directory = REVIEW / f'observation_{method}_review_v40'
        data = json.loads((directory / 'audit.json').read_text(encoding='utf-8'))
        decisions = json.loads((directory / 'visual_decisions.json').read_text(encoding='utf-8'))
        assert set(data) == set(decisions) == set(report)
        for video, cases in data.items():
            approved = {tuple(item) for item in decisions[video]['approve']}
            rejected = {tuple(item) for item in decisions[video]['reject']}
            occluded = {tuple(item) for item in decisions[video].get('partial_occlusion', ())}
            eligible = {(c['track_id'], c['left'], c['right']): c for c in cases['eligible']}
            assert not approved & rejected and approved | rejected == set(eligible)
            assert not approved & reviewed[video].keys()
            assert occluded <= approved
            for key in sorted(approved):
                case = eligible[key]
                for row in case['observations']:
                    if method == 'prompt':
                        row['evidence'] = 'prompt'
                    if key in occluded:
                        row['occluded_candidate'] = True
                reviewed[video][key] = case
    with (ROOT.parents[1] / 'data/manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        dimensions = {r['video_id']: (int(r['width']), int(r['height'])) for r in csv.DictReader(stream)}
    paths = sorted(source.glob('*.jsonl'))
    assert len(paths) == 13 and set(report) == set(dimensions)
    target.mkdir(exist_ok=True)
    total = Counter()
    patches = {}
    for path in paths:
        video = path.stem
        assignments = [] if args.followup else report[video]['assignments']
        counts, patches[video] = repair_video(
            path, assignments, list(reviewed[video].values()), dimensions[video], target,
        )
        total.update(counts)
        print(video, dict(counts), flush=True)
    assert total['frames'] == 26667 and total['boxes_before'] == (2176261 if args.followup else 2176260)
    assert total['boxes_after'] - total['boxes_before'] == total['redetect']
    (target / 'audit.json').write_text(
        json.dumps({'counts': dict(total), 'videos': patches}, indent=2), encoding='utf-8')
    print(dict(total), flush=True)


if __name__ == '__main__':
    main()
