"""Inventory the reserved CampusFlow benchmark without running or tuning a model."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data/final_v268_truck_bus_reviewed_25"
OUT = PROJECT / "reports/finetune_bdd_pilot"
DARK = {"hust_001","neu_001","huce_001"}
CLASSES = {"person","motorcycle","car","bus","truck"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare against the existing lock without rewriting it.")
    parser.add_argument("--include-image-bytes", action="store_true", help="Also lock or verify every image's contents.")
    args = parser.parse_args()
    lock_path = OUT / "campusflow_test_lock.json"
    expected = json.loads(lock_path.read_text(encoding="utf-8")) if args.verify else None
    hash_images = args.include_image_bytes or bool(expected and "frame_bytes_sha256_by_video" in expected)
    meta=json.loads((DATA/"dataset_manifest.json").read_text(encoding="utf-8"))
    videos=[]
    rows=[]
    excluded=Counter()
    frame_digests={}
    for video in meta["videos_included"]:
        ref=DATA/"labels/roi"/f"{video}.jsonl"
        frames=sorted((DATA/"frames"/video).glob("*.jpg"))
        if not frames:
            raise FileNotFoundError(video)
        digest=hashlib.sha256()
        image_digest=hashlib.sha256() if hash_images else None
        counts=Counter()
        with ref.open("rb") as stream:
            for image,line in zip(frames,stream,strict=True):
                digest.update(line)
                record=json.loads(line)
                assert int(image.stem)==record["frame_idx"], (video,image.name,record["frame_idx"])
                if image_digest is not None:
                    with image.open("rb") as source:
                        image_digest.update(image.name.encode("utf-8"))
                        image_digest.update(hashlib.file_digest(source,"sha256").digest())
                for box in record["detections"]:
                    name=box["class"]
                    if name not in CLASSES:
                        excluded[name]+=1
                        continue
                    x,y,u,v=box["xyxy"]
                    area=(u-x)*(v-y)
                    size="small" if area<32**2 else "medium" if area<96**2 else "large"
                    counts[name,size]+=1
        light="dark" if video in DARK else "day"
        videos.append(dict(video=video,lighting=light,frames=len(frames),label_sha256=digest.hexdigest()))
        if image_digest is not None:
            frame_digests[video]=image_digest.hexdigest()
            print(f"Hashed {len(frames)} images in {video}",flush=True)
        rows.extend((video,light,name,size,counts[name,size]) for name in sorted(CLASSES) for size in ("small","medium","large"))
    assert sum(v["frames"] for v in videos)==meta["frames_total"]
    assert sum(r[-1] for r in rows)+sum(excluded.values())==meta["roi_boxes_total"]
    lock=dict(release=DATA.name, role="held out from training and threshold selection",
              prior_benchmark_seen=True, videos=videos, excluded_videos=meta["videos_excluded"],
              excluded_boxes=dict(excluded), label_boxes=sum(r[-1] for r in rows),
              roi_sha256=hashlib.sha256((DATA/"roi_config.json").read_bytes()).hexdigest())
    if hash_images:
        lock["frame_bytes_sha256_by_video"]=frame_digests
    if args.verify:
        differs = sorted(key for key in expected.keys() | lock.keys() if expected.get(key) != lock.get(key))
        if differs:
            raise ValueError(f"CampusFlow test lock differs for: {', '.join(differs)}")
        print(f"Verified ROI and annotation content, frame IDs and counts for {len(videos)} videos.")
        return
    if lock_path.exists():
        previous=json.loads(lock_path.read_text(encoding="utf-8"))
        if any(lock.get(key)!=value for key,value in previous.items()):
            raise ValueError("Existing test lock differs. Refusing to replace it.")
    with (OUT/"campusflow_test_support.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(("video","lighting","class","size","boxes"))
        w.writerows(rows)
    lock_path.write_text(json.dumps(lock,indent=2),encoding="utf-8")
    print(len(videos), meta["frames_total"],lock["label_boxes"],dict(excluded))


if __name__=="__main__":
    main()
