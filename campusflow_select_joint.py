"""Choose and independently rescore the best class-wise CampusFlow configuration."""

import json
from pathlib import Path
import zipfile

import numpy as np

from campusflow_hybrid_verify import load_frame_boxes, save_frame_boxes
from campusflow_joint_micro import OUT
from campusflow_m04_ablation import ARCHIVE, CLASSES, manifest_and_rois
from campusflow_m05_truck_tracks import LABELS
from campusflow_report_transfer import IOU_KEYS, OUT as TRANSFER, describe, select_micro
from campusflow_track_refine import score_saved
from kaggle_baselines.runtime import write_json


def counts(record):
    return np.array([[[record[iou]['by_class'][cid][metric] for metric in ('TP', 'FP', 'FN')]
                      for cid in CLASSES] for iou in IOU_KEYS], dtype=np.int64)


def stage_history():
    reference = json.loads((TRANSFER / 'full.json').read_text())
    result = {'step_15': reference['baseline'], 'previous_best': reference['experiments']['all']['tuned']}
    for phase in ('sparse', 'dense'):
        scores = {}
        for stage in ('grid', 'joint', 'refine', 'calibrated', 'final_calibration'):
            report = OUT / phase / f'{stage}.json'
            if report.is_file():
                scores[stage] = json.loads(report.read_text())['by_iou']
        if scores:
            result[phase] = scores
    return result


def auxiliary_protocols():
    sparse = TRANSFER / 'full' / 'coco_v2'
    dense = OUT / 'dense_v2'
    protocols = {}
    for name, directory in (('sparse', sparse), ('dense', dense)):
        initial = sorted(directory.glob('native_*_000000.npz'))
        if initial:
            with np.load(initial[0], allow_pickle=False) as archive:
                protocols[name] = json.loads(archive['signature'].item())
    return protocols


def main():
    profiles = {}
    for phase in ('sparse', 'dense'):
        for name, file in ((phase, 'verified.json'), (phase + '_calibrated', 'verified_calibrated.json'),
                           (phase + '_final_calibrated', 'verified_final_calibrated.json')):
            record = OUT / phase / file
            if record.is_file():
                profiles[name] = json.loads(record.read_text())
    if not profiles:
        raise RuntimeError('No verified configurations to select from')
    for description in profiles.values():
        assert description['labels_sha256'] == next(iter(profiles.values()))['labels_sha256']
    tensors = {name: counts(record['by_iou']) for name, record in profiles.items()}
    routed = select_micro([{name: values[:, cid] for name, values in tensors.items()} for cid in range(5)])
    out = OUT / 'best'
    predictions = out / 'predictions'
    predictions.mkdir(parents=True, exist_ok=True)
    control = {}
    with zipfile.ZipFile(ARCHIVE) as images, zipfile.ZipFile(LABELS) as annotations:
        manifest, _ = manifest_and_rois(images)
        for video in sorted(manifest['videos_included']):
            length = manifest['per_video'][video]['frames']
            frames = np.arange(length)
            values, lineage = {}, {}
            for name in dict.fromkeys(routed):
                directory = Path(profiles[name]['predictions'])
                rows, offsets, signature = load_frame_boxes(directory / f'{video}.npz', frames)
                values[name] = rows, offsets
                lineage[name] = json.loads(signature)
            output = []
            for frame in frames:
                parts = []
                for cid, name in enumerate(routed):
                    rows, offsets = values[name]
                    part = rows[offsets[frame]:offsets[frame + 1]]
                    parts.append(part[part[:, 4] == cid])
                output.append(np.concatenate(parts))
            path = predictions / f'{video}.npz'
            signature = dict(sources=dict(zip(CLASSES, routed, strict=True)), lineage=lineage)
            save_frame_boxes(path, frames, output, json.dumps(signature, sort_keys=True))
            score = score_saved(path, frames, video, annotations)
            expected = np.stack([counts(profiles[name]['by_video'][video])[:, cid] for cid, name in enumerate(routed)], axis=1)
            np.testing.assert_array_equal(score, expected)
            control[video] = score
            print(f'Verified selected configuration: {video}', flush=True)
    totals = sum(control.values())
    np.testing.assert_array_equal(totals, np.stack([tensors[name][:, cid] for cid, name in enumerate(routed)], axis=1))
    recipe = {}
    for cid, name in zip(CLASSES, routed, strict=True):
        profile = profiles[name]
        rule = profile['configuration'][cid] if 'configuration' in profile else profile.get('selected_policies',
                                                                                             profile.get('base_policies'))[cid]
        recipe[cid] = dict(source=name, rule=rule, calibration=profile.get('policies', {}).get(cid), models=profile.get('models'))
    result = dict(frames=next(iter(profiles.values()))['frames'], labels_sha256=next(iter(profiles.values()))['labels_sha256'],
                  evaluation='class policies selected to maximize micro-F1 at IoU 0.25 on the fixed evaluation set',
                  configuration=recipe, by_iou=describe(totals), by_video={v: describe(m) for v, m in control.items()},
                  candidates={name: record['by_iou'] for name, record in profiles.items()},
                  auxiliary_protocols=auxiliary_protocols(), history=stage_history(), predictions=str(predictions))
    write_json(out / 'verified.json', result)
    print({k: v['f1'] for k, v in result['by_iou'].items()}, recipe, flush=True)


if __name__ == '__main__':
    main()
