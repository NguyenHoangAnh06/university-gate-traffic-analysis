"""Replay the locked D1 operating point without tuning on CampusFlow."""
import json
from collections import Counter
from datetime import datetime, timedelta, timezone

from inventory_campusflow_test import DATA, OUT
from score_frozen_campusflow import accumulate, row_from_counts
from predict_frozen_campusflow import CLASSES

REPORT = OUT / "micro_f1"


def main():
    lock = json.loads((OUT / "campusflow_test_lock.json").read_text())
    totals = Counter()
    done = 0
    total = sum(video["frames"] for video in lock["videos"])

    def progress(state):
        now = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
        (REPORT / "PROGRESS.md").write_text(
            f"# Micro F1\n\n{state} · {done}/{total} frame · {now}\n\n[Log](replay.log)\n",
            encoding="utf-8",
        )

    try:
        for video in lock["videos"]:
            name = video["video"]
            count = 0
            with (DATA / "labels" / "roi" / f"{name}.jsonl").open(encoding="utf-8") as refs, (
                OUT / "d1_far_crop_all11" / "ranked" / f"{name}.jsonl"
            ).open(encoding="utf-8") as predictions:
                for ref_line, pred_line in zip(refs, predictions, strict=True):
                    ref, pred = map(json.loads, (ref_line, pred_line))
                    if ref["frame_idx"] != pred["frame_idx"] or name != pred["video_id"]:
                        raise ValueError(f"Frame alignment mismatch in {name}")
                    for label in CLASSES:
                        truth = [box for box in ref["detections"] if box["class"] == label]
                        kept = [box for box in pred["detections"] if box["class"] == label and box["conf"] >= .25]
                        accumulate(truth, kept, totals)
                    count += 1
                    done += 1
                    if done % 200 == 0:
                        progress(f"Đang replay D1 · {name}")
            if count != video["frames"]:
                raise ValueError(f"Frame count mismatch in {name}: {count}")
        result = row_from_counts("all", "all", totals)
        expected = (649380, 68517, 496578)
        if tuple(result[key] for key in ("tp", "fp", "fn")) != expected:
            raise ValueError(f"D1 operating point differs: {result}")
        (REPORT / "baseline_replay.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        progress("Replay D1 hoàn tất")
    except Exception:
        progress("Replay D1 dừng do lỗi")
        raise


if __name__ == "__main__":
    main()
