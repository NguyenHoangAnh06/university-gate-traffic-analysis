"""Regenerate visual evidence for exact duplicate GT and the degenerate rows."""

from PIL import Image, ImageDraw

from detection_data.sources import BDD, VIS, REPORTS, ROOT, bdd_rows, exact_groups, locations, raw_bbox, source_items, vis_rows, xyxy

PAIR_GROUPS = [
    ("BDD train", ("559b242e-90cd7279", "6e09762a-bab508de")),
    ("VisDrone train A", ("0000239_06450_d_0000017", "0000239_06950_d_0000018")),
    ("VisDrone train B", ("9999950_00000_d_0000079", "9999950_00000_d_10000080")),
]
INVALID = [
    ("0000293_03401_d_0000939", 130),
    ("9999999_00590_d_0000267", 89),
    ("9999985_00000_d_0000020", 12),
]


def labeled_panel(path, dataset, payload):
    with Image.open(path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    count = 0
    colors = ("#68ff68", "#02bfff", "#ffff28", "#ff73e4", "#ff8950")
    for _, category, score, raw in source_items(dataset, payload):
        key = (BDD if dataset == "bdd100k" else VIS).get(category)
        coords = xyxy(dataset, raw_bbox(dataset, raw))
        if key is not None and coords and score in (None, 1):
            count += 1
            draw.rectangle(coords, outline=colors[key], width=2)
    return image, count


def main():
    out = REPORTS / "visualizations"
    out.mkdir(parents=True, exist_ok=True)
    bdd_images, bdd_source = locations("bdd100k", "train")
    vis_images, vis_source = locations("visdrone2019", "train")
    targets = {f"{name}.jpg" for name in PAIR_GROUPS[0][1]}
    bdd_records = {}
    for name, row in bdd_rows(bdd_source):
        if name in targets:
            bdd_records[name] = row
            if len(bdd_records) == len(targets):
                break
    for index, (title, stems) in enumerate(PAIR_GROUPS, 1):
        bdd = index == 1
        image_root = bdd_images if bdd else vis_images
        canvas = Image.new("RGB", (1500, 615), "#171717")
        draw = ImageDraw.Draw(canvas)
        draw.text((15, 12), title + " | same JPEG bytes | target boxes only", fill="white")
        for col, stem in enumerate(stems):
            name = f"{stem}.jpg"
            rows = bdd_records[name] if bdd else list(vis_rows(vis_source / f"{stem}.txt"))
            image, count = labeled_panel(image_root / name, "bdd100k" if bdd else "visdrone2019", rows)
            image.thumbnail((735, 550))
            x = 10 + 750 * col
            draw.text((x, 40), f"{name} | {count} boxes", fill="white")
            canvas.paste(image, (x, 61))
        canvas.save(out / f"train_duplicate_{index}.jpg", quality=92)
    canvas = Image.new("RGB", (1280, 460), "#171717")
    draw = ImageDraw.Draw(canvas)
    for i, (stem, number) in enumerate(INVALID):
        raw = next(raw for line, raw, _ in vis_rows(vis_source / f"{stem}.txt") if line == number)
        x, y, w, h = map(int, raw[:4])
        with Image.open(vis_images / f"{stem}.jpg") as source:
            left, top = max(0, x - 75), max(0, y - 65)
            crop = source.crop((left, top, min(source.width, left + 150), min(source.height, top + 130)))
            crop = crop.resize((420, 364), Image.Resampling.NEAREST)
        left_canvas = i * 426
        canvas.paste(crop, (left_canvas, 70))
        draw.text((left_canvas + 3, 14), f"{stem} | line {number}", fill="white")
        draw.text((left_canvas + 3, 37), ",".join(raw), fill="white")
        px, py = left_canvas + (x - left) * 2.8, 70 + (y - top) * 2.8
        draw.line((px, py, px + w * 2.8, py), fill="#ff40d0", width=3)
    canvas.save(out / "invalid_geometry_locations.jpg", quality=93)


if __name__ == "__main__":
    main()
