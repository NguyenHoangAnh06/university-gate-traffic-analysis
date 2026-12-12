"""Publish CampusFlow reports for completed benchmark runs."""

import argparse
import csv
import json
from pathlib import Path


MODELS = ('M05', 'M04', 'M03', 'M02')
STAGES = {
    'baseline': 'Toàn khung ban đầu', 'crop': 'Thêm vùng cắt',
    'highres': 'Tăng độ phân giải toàn khung', 'merged_nms': 'Lọc trùng sau gộp',
    'source_thresholds': 'Tách ngưỡng theo nguồn', 'crop_verify': 'Xác minh bằng vùng cắt',
    'truck_final': 'Hậu xử lý xe tải', 'truck_corner_only': 'Chỉ lọc góc',
    'truck_track_only': 'Chỉ chấm điểm theo lượt',
}


def completion_report(root, models=MODELS):
    names = []
    for model in models:
        source = root / f'{model}.json'
        if not source.is_file():
            return None
        report = json.loads(source.read_text(encoding='utf-8'))
        expected = report['protocol']['videos']
        actual = {video: data['frames'] for video, data in report['videos'].items()}
        if not report['complete'] or expected != actual or len(actual) != 11 or sum(actual.values()) != 21927:
            return None
        names.append(report['protocol']['name'])
    summary = root / 'summary.csv'
    if not summary.is_file():
        return None
    with summary.open(encoding='utf-8', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['model'] in names]
    if (len(rows) != len(models) * len(STAGES)
            or {(row['model'], row['stage']) for row in rows} != {(n, s) for n in names for s in STAGES}
            or any(row['complete'] != 'True' or row['frames'] != '21927' for row in rows)):
        return None

    lines = ['KẾT QUẢ BENCHMARK CAMPUSFLOW', '',
             '11 clip, 21.927 khung mỗi mô hình. F1 tại IoU 0,50.',
             'Mọi lượt dùng trọng số COCO ban đầu của từng mô hình.', '']
    for name in names:
        results = [row for row in rows if row['model'] == name]
        stages = [row for row in results if row['applicable'] == 'True']
        best = max((row for row in stages if row['stage'] not in ('truck_corner_only', 'truck_track_only')),
                   key=lambda row: float(row['f1']))
        lines.extend([name, f"Micro-F1 cao nhất: {STAGES[best['stage']]} ({float(best['f1']):.2%})."])
        for row in results:
            stage = STAGES[row['stage']]
            if row['applicable'] != 'True':
                lines.append(f'  {stage} — không áp dụng cho đầu vào cố định 300×300.')
                continue
            fps = f" | {float(row['fps']):.2f} FPS" if row['fps'] else ''
            lines.append(f"  {stage} — Micro-F1 {float(row['f1']):.2%} | "
                         f"Macro-F1 {float(row['macro_f1']):.2%} | "
                         f"F1 xe tải {float(row['truck_f1']):.2%}{fps}")
        lines.append('')
    lines.extend(['Số liệu chi tiết theo từng lớp: summary.csv',
                  'Các ngưỡng dùng để chuyển trực tiếp từ YOLO sang TorchVision.'])
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    parser.add_argument('--model', choices=MODELS, action='append')
    args = parser.parse_args()
    models = args.model or MODELS
    report = completion_report(args.run_directory, models)
    if report is None:
        raise SystemExit(2)
    filename = f'{models[0]}_report.txt' if len(models) == 1 else 'completion_report.txt'
    destination = args.run_directory / filename
    temp = destination.with_suffix('.part')
    temp.write_text(report, encoding='utf-8-sig')
    temp.replace(destination)
