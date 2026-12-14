"""Recreate the M05 car boxes at the operating point used in the hybrid."""

from concurrent.futures import ThreadPoolExecutor
import json
import time
import zipfile

import numpy as np
import torch

from campusflow_m04_ablation import ARCHIVE, CLASSES, image_array, manifest_and_rois, saved
from campusflow_m05_class_thresholds import predict
from campusflow_m05_frame_predictions import CHUNK
from campusflow_m05_tiled_inference import OUT as M05_REPORT
from campusflow_m05_truck_tracks import LABELS
from campusflow_relabel_eval import DESTINATION
import run_inference


OUT = DESTINATION / "hybrid_coco_m05_025"


@torch.inference_mode()
def main():
    directory = OUT / "m05_car"
    directory.mkdir(parents=True, exist_ok=True)
    source = json.loads((M05_REPORT / "summary.json").read_text())
    assert source["checkpoint_sha256"] == run_inference.EXPECTED_HASH
    patch = json.loads(LABELS.with_name("ket_qua_cham_lai.json").read_text())
    signature = json.dumps({"checkpoint_sha256": source["checkpoint_sha256"],
                            "labels_sha256": source["labels_sha256"],
                            "original_labels_sha256": patch["original_labels_sha256"],
                            "settings": source["whole_frame_settings"]}, sort_keys=True)
    config = [source["whole_frame_settings"][name] for name in CLASSES]
    car = CLASSES.index("car")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    model = run_inference.load_model()
    model.roi_heads.nms_thresh = .20
    # The model cap ranks by score, so proposals below the car cutoff cannot displace a kept car.
    car_conf = np.float32(config[car]["confidence"])
    model.roi_heads.score_thresh = float(np.nextafter(car_conf, np.float32(0.)))
    start = time.perf_counter()
    with zipfile.ZipFile(ARCHIVE) as archive, ThreadPoolExecutor(max_workers=2) as pool:
        manifest, rois = manifest_and_rois(archive)
        assert manifest["labels_archive_sha256"] == patch["original_labels_sha256"]
        for video in sorted(manifest["videos_included"]):
            length = manifest["per_video"][video]["frames"]
            for lo in range(0, length, CHUNK):
                hi = min(lo + CHUNK, length)
                frames = np.arange(lo, hi)
                target = directory / f"{video}_{lo:06d}.npz"
                if target.exists():
                    with np.load(target, allow_pickle=False) as cache:
                        assert cache["signature"].item() == signature
                        np.testing.assert_array_equal(cache["frames"], frames)
                    continue

                def decode(pos):
                    return [pool.submit(image_array, archive, f"final_v268/frames/{video}/{i:06d}.jpg")
                            for i in range(pos, min(pos + 2, hi))]

                pending = decode(lo)
                rows, offsets = [], [0]
                for pos in range(lo, hi, 2):
                    batch = [job.result().cuda().float().div_(255) for job in pending]
                    pending = decode(pos + len(batch))
                    for frame, result in enumerate(predict(model, batch, [config]), pos):
                        value, _ = result[0]
                        boxes = value[value[:, 5] == car, :4].astype(np.float64)
                        boxes = boxes[saved.in_roi(boxes, rois[video](frame))]
                        rows.append(boxes)
                        offsets.append(offsets[-1] + len(boxes))
                partial = target.with_suffix(".part")
                with partial.open("wb") as stream:
                    np.savez_compressed(stream, rows=np.concatenate(rows), offsets=offsets,
                                        frames=frames, signature=signature)
                partial.replace(target)
                print(f"{video}: {hi}/{length} | {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
