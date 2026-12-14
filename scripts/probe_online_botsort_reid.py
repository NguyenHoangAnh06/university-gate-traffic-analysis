"""Ablate appearance within BoT-SORT association on external Yangon sequences."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import ultralytics
from ultralytics.cfg import get_cfg
from ultralytics.engine.results import Boxes
from ultralytics.trackers import BOTSORT

from benchmark_tracking import digest, identity, ratio, score_input, write
from probe_yangon_tracking import embedding_descriptor
from tune_bytetrack_yangon import read_sequences


def replay(sequence, descriptor, threshold):
    size, frames, reference = sequence
    cfg = get_cfg(str(Path(ultralytics.__file__).parent / "cfg/trackers/botsort.yaml"))
    cfg.gmc_method = "none"
    cfg.with_reid = False
    tracker = BOTSORT(cfg)
    tracker.args.with_reid = threshold is not None
    if threshold is not None:
        tracker.appearance_thresh = threshold
    results = []
    start = perf_counter()
    for idx, frame in enumerate(frames):
        if threshold is not None:
            def encoder(_image, bboxes):
                features = []
                for x,y,w,h,*_ in bboxes.tolist():
                    feature = descriptor(idx, (x-w/2, y-h/2, x+w/2, y+h/2))
                    if feature is None:
                        raise ValueError(f"Empty crop at frame {idx}")
                    features.append(feature)
                return features
            tracker.encoder = encoder
        matrix = np.asarray([[*b["xyxy"],b["conf"],0] for b in frame],dtype=np.float32).reshape(-1,6)
        output = tracker.update(Boxes(matrix,size), img=np.empty((1,1,3),dtype=np.uint8))
        ids = {int(row[-1]):int(row[4]) for row in output}
        results.append([dict(box,track_id=ids.get(i,-(idx*1000000+i+1))) for i,box in enumerate(frame)])
    counts = identity(score_input(reference,results)[0])
    return dict(**counts, **ratio(counts), replay_seconds=perf_counter()-start)


class CachedAppearance:
    def __init__(self, image_path, cache_file):
        self.image_path = image_path
        self.cache_file = cache_file
        self.encoder = None
        self.values = {}
        self.hits = 0
        self.misses = 0
        self.encode_seconds = 0.0
        if cache_file.is_file():
            with np.load(cache_file, allow_pickle=False) as archive:
                self.values = dict(zip(archive["keys"].tolist(), archive["vectors"], strict=True))

    def __call__(self, idx, xyxy):
        key = json.dumps((idx, tuple(round(x) for x in xyxy)), separators=(",", ":"))
        if key not in self.values:
            if self.encoder is None:
                self.encoder = embedding_descriptor(self.image_path, minimum_crop=1)
            start = perf_counter()
            vector = self.encoder(idx, xyxy)
            self.encode_seconds += perf_counter()-start
            if vector is None:
                return None
            self.values[key] = vector.astype(np.float16)
            self.misses += 1
        else:
            self.hits += 1
        return self.values[key].astype(np.float32)

    def save(self):
        temporary = self.cache_file.with_suffix(".partial")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, keys=list(self.values), vectors=list(self.values.values()))
        temporary.replace(self.cache_file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--embedding-cache", type=Path, required=True)
    args = parser.parse_args()
    index=defaultdict(list)
    with args.cache.open(encoding="utf-8") as stream:
        for row in map(json.loads,stream):
            name,frame=row["frame"].rsplit("_",1)
            index[name].append(int(frame))
    dev=("Yangon_II_12","Yangon_II_23")
    holdout="Yangon_II_34"
    scores={}
    cache_stats = {}
    args.embedding_cache.mkdir(parents=True, exist_ok=True)
    import torch
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth"
    if not checkpoint.is_file():
        from torchvision.models import ResNet18_Weights, resnet18
        resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model_hash = digest(checkpoint)
    for name, sequence in read_sequences(args.cache,args.dataset).items():
        def image_path(i):
            return args.dataset/name/f"{index[name][i]:03d}.jpg"
        checksum = hashlib.sha256(("resnet18_imagenet_v1_min1_fp16:" + model_hash +
                                   ":" + ":".join(digest(image_path(i)) for i in range(len(index[name])))).encode()).hexdigest()
        descriptor = CachedAppearance(image_path, args.embedding_cache / f"{name}_{checksum}.npz")
        scores[name]={ str(threshold):replay(sequence,descriptor,threshold) for threshold in (None,.75,.85,.95)}
        descriptor.save()
        cache_stats[name] = dict(hits=descriptor.hits, misses=descriptor.misses, encode_seconds=descriptor.encode_seconds)
        print(name,flush=True)
    dev_scores={}
    for config in scores[dev[0]]:
        counts=sum((Counter({k:scores[name][config][k] for k in ("IDTP","IDFN","IDFP")}) for name in dev),Counter())
        dev_scores[config]=ratio(counts)["IDF1"]
    best=max(dev_scores,key=dev_scores.get)
    selected=best if dev_scores[best]-dev_scores["None"]>=.005 else "None"
    write(args.output,dict(encoder="ResNet18 ImageNet",dev=dev,holdout=holdout,dev_idf1=dev_scores,
                           selected=selected,selected_holdout=scores[holdout][selected],scores=scores,cache_stats=cache_stats,model_sha256=model_hash))


if __name__=="__main__":
    main()
