import json
import math
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "candidate_triage.json").read_text(encoding="utf-8"))
OUT = HERE / "focus_frames"
OUT.mkdir(exist_ok=True)
BASE = "http://127.0.0.1:8765/api/image"

# Manually prioritized from the broad contact-sheet scan for class/furniture ambiguity.
FOCUS = {
    ("huce_001", 37188), ("huce_001", 42432), ("huce_001", 11413),
    ("huce_002", 7146), ("huce_003", 19609), ("huce_003", 42960),
    ("hust_001", 36456), ("hust_001", 4088), ("hust_002", 5456),
    ("hust_003", 38754), ("hust_003", 8436), ("hust_003", 12235),
    ("ptit_001", 308), ("ptit_001", 3386), ("ptit_002", 8),
    ("ptit_002", 6270), ("ptit_002", 16446),
}


def font(size=24):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def main():
    for item in DATA["candidates"]:
        if (item["video"], item["track_id"]) not in FOCUS:
            continue
        index = len(item["frames"]) // 2
        frame = item["frames"][index]
        box = item["boxes"][index]
        url = f"{BASE}/{item['video']}/{frame}.jpg"
        request = urllib.request.Request(url, headers={"Cache-Control": "no-cache"})
        with urllib.request.urlopen(request, timeout=60) as response:
            import io
            image = Image.open(io.BytesIO(response.read())).convert("RGB")
        draw = ImageDraw.Draw(image)
        x1, y1, x2, y2 = box
        draw.rectangle((x1, y1, x2, y2), outline=(0, 255, 50), width=max(3, image.width // 500))
        title = f"{item['video']} ID{item['track_id']} {item['class']} f{frame}"
        draw.text((10, 8), title, fill="yellow", stroke_width=1, stroke_fill="black", font=font(28))
        pad = max(90, int(max(x2 - x1, y2 - y1) * 4.0))
        xa, ya = max(0, int(x1) - pad), max(0, int(y1) - pad)
        xb, yb = min(image.width, math.ceil(x2) + pad), min(image.height, math.ceil(y2) + pad)
        crop = image.crop((xa, ya, xb, yb))
        crop = crop.resize((crop.width * 3, crop.height * 3), Image.Resampling.LANCZOS)
        full = image.copy()
        full.thumbnail((960, 700), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (full.width + crop.width + 20, max(full.height, crop.height + 60)), (30, 30, 30))
        canvas.paste(full, (0, 45))
        canvas.paste(crop, (full.width + 20, 45))
        labels = ImageDraw.Draw(canvas)
        labels.text((10, 7), title, fill="white", font=font(26))
        labels.text((full.width + 20, 7), "3x detail crop", fill="white", font=font(24))
        canvas.save(OUT / f"{item['video']}_id{item['track_id']}_f{frame}.jpg", quality=94)
        print("Wrote", item["video"], item["track_id"], frame, flush=True)


if __name__ == "__main__":
    main()
