"""Restore frame-level M05 detections at the selected CampusFlow operating point."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from campusflow_m04_ablation import ARCHIVE, image_array, manifest_and_rois, read_json
from campusflow_relabel_eval import DESTINATION
import run_inference


OUT = DESTINATION / "frame_audit"
PREDICTIONS = OUT / "predictions"
START_WITH = ("hust_002", "hust_001", "huce_002", "neu_001")
CHUNK = 200


@torch.inference_mode()
def main():
    inputs = read_json(DESTINATION / "joint_nms_summary.json")
    assert inputs["complete"] and inputs["model"] == "m05"
    assert inputs["checkpoint_sha256"] == run_inference.EXPECTED_HASH
    best = inputs["best_across_evaluation_ious"]
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    model = run_inference.load_model()
    model.roi_heads.nms_thresh = best["nms"]
    signature = json.dumps({"labels_sha256": inputs["labels_sha256"], "nms": best["nms"],
                            "checkpoint_sha256": inputs["checkpoint_sha256"]})
    start = time.perf_counter()
    with zipfile.ZipFile(ARCHIVE) as archive, ThreadPoolExecutor(max_workers=2) as pool:
        manifest, _ = manifest_and_rois(archive)
        assert manifest["labels_archive_sha256"] == inputs["labels_sha256"]
        videos = (*START_WITH, *sorted(set(manifest["videos_included"]) - set(START_WITH)))
        for video in videos:
            count = manifest["per_video"][video]["frames"]
            for lo in range(0, count, CHUNK):
                hi = min(lo + CHUNK, count)
                path = PREDICTIONS / f"{video}_{lo:06d}.npz"
                if path.exists():
                    with np.load(path, allow_pickle=False) as old:
                        assert old["signature"].item() == signature
                        np.testing.assert_array_equal(old["frames"], np.arange(lo, hi))
                    continue

                def decode(pos):
                    return [pool.submit(image_array, archive, f"final_v268/frames/{video}/{i:06d}.jpg")
                            for i in range(pos, min(hi, pos + 2))]

                offsets = [0]
                rows = []
                pending = decode(lo)
                for pos in range(lo, hi, 2):
                    images = [job.result().cuda().float().div_(255) for job in pending]
                    pending = decode(pos + len(images))
                    outputs = model(images)
                    for output in outputs:
                        all_rows = torch.cat((output["boxes"], output["scores"][:, None],
                                              (output["labels"][:, None] - 1).to(output["boxes"])), dim=1)
                        # Keep low-confidence detections for miss diagnosis.
                        value = all_rows[output["scores"] >= 0.02].cpu().numpy()
                        assert np.isfinite(value).all()
                        rows.append(value)
                        offsets.append(offsets[-1] + len(value))
                assert len(rows) == hi - lo
                partial = path.with_suffix(".part")
                with partial.open("wb") as sink:
                    np.savez_compressed(sink, signature=signature, frames=np.arange(lo, hi),
                                        offsets=offsets, rows=np.concatenate(rows))
                partial.replace(path)
                print(f"{video}: {hi}/{count} | {time.perf_counter()-start:.1f}s", flush=True)
            print(f"{video}: complete", flush=True)


if __name__ == "__main__":
    main()
