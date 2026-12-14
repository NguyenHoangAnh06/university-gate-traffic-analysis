import io
import json
import math
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
GAP = HERE.parent
DATA = json.loads((GAP / "static_object_review_v103.json").read_text(encoding="utf-8"))
OUT = HERE / "long_track_focus_frames"
OUT.mkdir(exist_ok=True)
BASE = "http://127.0.0.1:8765/api/image"

FOCUS = {
    ("hust_001", 63438), ("hust_001", 58626),
    ("hust_002", 1190), ("hust_003", 53478),
    ("huce_001", 18900),
    ("ptit_001", 3422), ("ptit_001", 12318),
    ("ptit_002", 12552), ("ptit_002", 16860),
    ("vutm_002", 32076),
}


def font(size=22):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def main():
    for video, tracks in DATA.items():
        for track in tracks:
            if (video, track["track_id"]) not in FOCUS:
                continue
            panels = []
            for sample in track["samples"]:
                frame = sample["frame"]
                box = sample["box"]["xyxy"]
                request = urllib.request.Request(f"{BASE}/{video}/{frame}.jpg", headers={"Cache-Control": "no-cache"})
                with urllib.request.urlopen(request, timeout=60) as response:
                    image = Image.open(io.BytesIO(response.read())).convert("RGB")
                x1, y1, x2, y2 = box
                draw = ImageDraw.Draw(image)
                draw.rectangle((x1, y1, x2, y2), outline=(0, 255, 50), width=max(3, image.width // 500))
                draw.text((8, 7), f"{video} ID{track['track_id']} f{frame}", fill="yellow", stroke_width=1, stroke_fill="black", font=font(24))
                pad = max(80, int(max(x2 - x1, y2 - y1) * 2.8))
                crop = image.crop((max(0, int(x1) - pad), max(0, int(y1) - pad),
                                   min(image.width, math.ceil(x2) + pad), min(image.height, math.ceil(y2) + pad)))
                crop.thumbnail((430, 280), Image.Resampling.LANCZOS)
                tile = Image.new("RGB", (450, 320), (28, 28, 28))
                tile.paste(crop, ((450 - crop.width) // 2, 28 + (280 - crop.height) // 2))
                ImageDraw.Draw(tile).text((8, 7), f"f{frame}", fill="white", font=font(19))
                panels.append(tile)
            canvas = Image.new("RGB", (450 * len(panels), 362), (25, 25, 25))
            ImageDraw.Draw(canvas).text((8, 5), f"{video} ID{track['track_id']} {track['class']} observations={track['observations']}", fill="white", font=font(22))
            for i, panel in enumerate(panels):
                canvas.paste(panel, (450 * i, 34))
            path = OUT / f"{video}_id{track['track_id']}.jpg"
            canvas.save(path, quality=94)
            print("Wrote", path.name, flush=True)


if __name__ == "__main__":
    main()
