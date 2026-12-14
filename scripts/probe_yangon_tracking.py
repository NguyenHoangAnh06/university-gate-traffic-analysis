"""Screen tracker configurations on Yangon motorcycle sequences with source IDs."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from benchmark_tracking import METHODS, identity, iou, matches, ratio, replay, score_input, split, write
from probe_vntraffic_tracking import descriptor, stitch

CONFIGS = [(0, 0, 0)] + [(g, i, w) for g, i in ((10, .50), (20, .60), (40, .70), (60, .80)) for w in (0, .2, .4)]


def embedding_descriptor(image_path, minimum_crop=12):
    from functools import lru_cache
    import torch
    import torch.nn.functional as F
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.IMAGENET1K_V1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model = model.eval().to(device)
    transform = weights.transforms()

    @lru_cache(maxsize=None)
    def embed(frame, box):
        with Image.open(image_path(frame)) as image:
            x1, y1, x2, y2 = map(round, box)
            bounds = max(0, x1), max(0, y1), min(image.width, x2), min(image.height, y2)
            if min(bounds[2]-bounds[0], bounds[3]-bounds[1]) < minimum_crop:
                return None
            tensor = transform(image.crop(bounds).convert("RGB")).unsqueeze(0).to(device)
        with torch.inference_mode():
            return F.normalize(model(tensor), dim=1)[0].cpu().numpy()

    return embed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--embedding", action="store_true")
    args = parser.parse_args()
    sequences = defaultdict(list)
    with args.cache.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            name, frame = record["frame"].rsplit("_", 1)
            sequences[name].append((int(frame), record))
    output = {}
    for name, records in sorted(sequences.items()):
        source = args.dataset / name
        truth = defaultdict(list)
        ids = {}
        with (source / "annotation.csv").open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                x, y, w, h = (float(row[field]) for field in ("x", "y", "w", "h"))
                truth[int(row["frame_id"])].append(dict(track_id=ids.setdefault(row["track_id"], len(ids)), xyxy=[x, y, x+w, y+h]))
        frames, reference = [], []
        for idx, r in records:
            known = truth[idx]
            pairs = matches(iou(r["truth"], known), .999)
            if len(pairs) != len(r["truth"]):
                raise ValueError(f"Missing exact GT mapping at {name}/{idx}")
            reference.append([known[j] for _, j in pairs])
            frames.append(split(dict(box, **{"class": "motorcycle"}) for box in r["predictions"] if box["conf"] >= .25))
        with Image.open(source / f"{records[0][0]:03d}.jpg") as image:
            size = image.height, image.width
        build_descriptor = embedding_descriptor if args.embedding else descriptor
        appearance = build_descriptor(lambda index: source / f"{records[index][0]:03d}.jpg")
        output[name] = {}
        for method in METHODS:
            track = replay(method, frames, size)["motorcycle"]
            for gap, overlap, weight, motion in [(g, i, w, m) for g, i, w in CONFIGS for m in ((False, True) if g else (False,))]:
                linked, n = stitch(track, gap, overlap, appearance if weight else None, weight, motion) if gap else (track, 0)
                counts = identity(score_input(reference, linked)[0])
                output[name][f"{method}:{gap}:{weight}:{int(motion)}"] = dict(**counts, **ratio(counts), links=n)
        print(f"Completed {name}", flush=True)
    dev = ["Yangon_II_12", "Yangon_II_23"]
    validation = "Yangon_II_34"
    configs = sorted(output[dev[0]])

    def pooled(config):
        counts = sum((Counter({k: output[s][config][k] for k in ("IDTP", "IDFP", "IDFN")})
                      for s in dev), Counter())
        return ratio(counts)["IDF1"]

    pick = max(configs, key=lambda c: (pooled(c), c.endswith(":0:0:0")))
    write(args.output, dict(appearance="resnet18_imagenet" if args.embedding else "hsv", dev=dev, validation=validation, selected=pick, selected_dev_idf1=pooled(pick),
                            selected_validation=output[validation][pick], results=output))


if __name__ == "__main__":
    main()





