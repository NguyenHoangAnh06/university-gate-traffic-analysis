"""Cache motorcycle predictions for intact, public HELMET sequences."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import pilot_d1_far_crops as pilot
from score_d1_bdd_dark import stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    pilot.ROOT = args.output
    pilot.TOTAL = sum(map(len, manifest["sequences"].values()))
    pilot.progress("Loading HELMET sample", 0)
    model = pilot.YOLO(str(args.checkpoint.resolve(strict=True)))
    selected = {index: name for index, name in model.names.items() if name == "motorcycle"}
    if len(selected) != 1:
        raise ValueError("Checkpoint has no unique motorcycle class")
    done = 0
    pending = args.output / "predictions.part"
    with pending.open("w", encoding="utf-8") as output:
        for sequence, indices in manifest["sequences"].items():
            folder = args.data / sequence
            refs = defaultdict(list)
            with (folder / "annotation.csv").open(encoding="utf-8") as annotation:
                for row in csv.DictReader(annotation):
                    frame = int(row["frame_id"])
                    x, y, w, h = [float(row[key]) for key in ("x", "y", "w", "h")]
                    if frame not in indices or w <= 0 or h <= 0:
                        raise ValueError(f"Invalid label at {sequence}/{frame}")
                    refs[frame].append(dict(label="motorcycle", xyxy=[x, y, x+w, y+h]))
            files = [str(folder / f"{idx:03d}.jpg") for idx in indices]
            results = stream(model, files, selected, True, on_batch=lambda _: None, full_imgsz=1536)
            for index, result in zip(indices, results, strict=True):
                if int(Path(result.path).stem) != index:
                    raise ValueError(f"Frame alignment mismatch at {sequence}/{index}")
                predictions = [dict(label="motorcycle", conf=conf, xyxy=[x, y, u, v])
                               for x, y, u, v, conf, _ in result.boxes.data.tolist()]
                output.write(json.dumps(dict(frame=f"{sequence}_{index}", group="Yangon_II",
                                             truth=refs[index], predictions=predictions)) + "\n")
                done += 1
                if done % 20 == 0:
                    pilot.progress(f"HELMET {sequence}", done)
    if done != pilot.TOTAL:
        raise ValueError(f"Expected {pilot.TOTAL} frames, wrote {done}")
    pending.replace(args.output / "predictions.jsonl")
    pilot.progress("HELMET sample complete", done, "Complete")


if __name__ == "__main__":
    main()
