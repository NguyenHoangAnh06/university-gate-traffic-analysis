"""Replay tracked gate crossings for the four reviewed camera views."""
import csv
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from rider_fusion import fuse

DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent
sys.path.insert(0, str(ROOT / "scripts"))
from count_tracking_crossings import crossings


def main():
    reports = ROOT / "reports/tracking"
    lines = json.loads((DEMO / "gate_keyframes.json").read_bytes())
    dataset = ROOT / "data/final_v268_truck_bus_reviewed_25/frames"
    results = {}
    sheet = Image.new("RGB", (1440, 290 * ((len(lines) + 2) // 3)), "#151e23")
    expected = json.loads((reports / "detect_final/per_video.json").read_bytes())
    frame_counts = {clip["video"]: clip["frames"] for clip in expected}
    if set(lines) != set(frame_counts):
        raise ValueError("Expected a line for all 11 benchmark clips")
    for position, (clip, config) in enumerate(lines.items()):
        source = reports / "baselines/botsort" / f"{clip}.jsonl"
        with source.open(encoding="utf-8") as stream:
            rows = list(map(json.loads, stream))
        if [row["frame_idx"] for row in rows] != list(range(frame_counts[clip])):
            raise ValueError(f"Frame coverage mismatch for {clip}")
        merged = fuse(rows)
        events = list(crossings(merged, config["line"], margin=8, max_gap=10, keyframes=config["keyframes"]))
        counts = dict.fromkeys(("person", "motorcycle", "car", "bus", "truck"), 0)
        for event in events:
            counts[event["category"]] += 1
        assigned = {(b["class"], b["track_id"]) for row in merged for b in row["detections"] if b["assigned"]}
        results[clip] = {**config, "seconds": len(rows) / 10, "riders": True, "counts": counts,
                         "raw_boxes": sum(len(row["detections"]) for row in rows),
                         "assigned_tracks": len(assigned)}
        with Image.open(dataset / clip / "000300.jpg") as frame:
            image = frame.convert("RGB")
        ImageDraw.Draw(image).line(config["line"], fill="#a8ed90", width=10)
        image.thumbnail((480, 270))
        x, y = position % 3 * 480, position // 3 * 290
        sheet.paste(image, (x, y + 20))
        ImageDraw.Draw(sheet).text((x + 8, y + 4), clip.upper(), fill="white")
        print(clip, counts, flush=True)
    (DEMO / "static/gate_counts.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sheet.save(reports / "gate_count_lines.jpg")
    with (reports / "gate_counts_by_school.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("clip", "seconds", "raw_boxes", "assigned_tracks", "person", "motorcycle", "car", "bus", "truck"))
        for clip, result in results.items():
            writer.writerow((clip, result["seconds"], result["raw_boxes"], result["assigned_tracks"], *result["counts"].values()))


if __name__ == "__main__":
    main()
