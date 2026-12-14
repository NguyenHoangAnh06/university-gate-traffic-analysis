"""Render the next unreviewed ROI gap pairs from the local label editor."""
import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1] / 'review/tracker_all13/gap_redetection_review'


def key(row):
    return row['video'], row['from_track_id'], row['to_track_id'], row['from_interval'][1], row['to_interval'][0]


def render(item):
    index, row = item
    video, _, _, left, right = key(row)
    boxes = [row['from_box'], row['to_box']]
    origin = [max(0, int(min(b[k] for b in boxes)) - 45) for k in range(2)]
    end = [int(max(b[k] for b in boxes)) + 45 for k in (2, 3)]
    tile = Image.new('RGB', (640, 160))
    for j, frame in enumerate((left, left + (right-left)//3, left + 2*(right-left)//3, right)):
        with urlopen(f'http://127.0.0.1:8806/api/image/{video}/{frame}.jpg', timeout=30) as response:
            image = Image.open(io.BytesIO(response.read())).convert('RGB')
        image = image.crop((*origin, min(end[0], image.width), min(end[1], image.height)))
        if j in (0, 3):
            local = tuple(x-y for x,y in zip(boxes[j//3], origin * 2))
            ImageDraw.Draw(image).rectangle(local, outline='lime', width=2)
        image.thumbnail((160, 136))
        tile.paste(image, (j*160, 22))
        ImageDraw.Draw(tile).text((j*160+3, 3), f'{index} {video} f{frame}', fill='white')
    return tile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=int)
    parser.add_argument('--count', type=int, default=24)
    args = parser.parse_args()
    seen = {key(row) for file in ROOT.glob('roi_gap_visual_batch*/candidates.json')
            for row in json.loads(file.read_text(encoding='utf-8'))}
    queue = json.loads((ROOT / 'roi_long_gap_queue_v268.json').read_text(encoding='utf-8'))
    eligible = [row for row in queue if not row['competing_pairs'] and key(row) not in seen]
    rows = sorted(eligible, key=lambda r: (r['missing_frames'], -r['candidate_score_heuristic']))[:args.count]
    output = ROOT / f'roi_gap_visual_batch{args.batch}'
    output.mkdir(exist_ok=False)
    with ThreadPoolExecutor(max_workers=6) as pool:
        tiles = list(pool.map(render, enumerate(rows, 1)))
    for start in range(0, len(tiles), 12):
        page = tiles[start:start+12]
        sheet = Image.new('RGB', (1280, 160*((len(page)+1)//2)))
        for i, tile in enumerate(page):
            sheet.paste(tile, (i % 2 * 640, i // 2 * 160))
        sheet.save(output / f'contacts_{start//12+1}.jpg', quality=94)
    (output / 'candidates.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print(f'Rendered {len(rows)} of {len(eligible)} remaining isolated pairs')


if __name__ == '__main__':
    main()
