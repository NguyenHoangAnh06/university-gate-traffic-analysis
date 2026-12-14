"""Refresh progress for the active detector run."""
import csv
import json
import time
from datetime import datetime, timezone

from pathlib import Path

project = Path(__file__).resolve().parents[1]
out = project / 'review/model_detector_all13/yolo26x_1920_10fps'
with (project / 'data/manifest.csv').open(encoding='utf-8-sig') as stream:
    videos = [row['video_id'] for row in csv.DictReader(stream)]
totals = {}
for name in videos:
    with (project / f'data/frame_mapping_sampled/candidate/{name}.csv').open(encoding='utf-8-sig') as stream:
        totals[name] = sum(1 for _ in csv.DictReader(stream))

while True:
    rows = {}
    for name, total in totals.items():
        partial = out / f'{name}.partial'
        try:
            with partial.open('rb') as stream:
                seen = sum(line.endswith(b'\n') for line in stream)
        except FileNotFoundError:
            seen = 0
        complete = (out / f'{name}.jsonl').is_file()
        rows[name] = {'frames_written': total if complete else min(seen, total),
                      'frames_total': total, 'complete': complete}
    done = sum(row['complete'] for row in rows.values())
    written = sum(row['frames_written'] for row in rows.values())
    progress = {'updated_utc': datetime.now(timezone.utc).isoformat(),
                'videos_complete': done, 'videos_total': len(videos),
                'frames_written': written, 'frames_total': sum(totals.values()),
                'percent': round(100 * written / sum(totals.values()), 2),
                'videos': rows}
    temp = out / 'progress.tmp'
    temp.write_text(json.dumps(progress, indent=2), encoding='utf-8')
    temp.replace(out / 'progress.json')
    if done == len(videos):
        break
    time.sleep(10)
