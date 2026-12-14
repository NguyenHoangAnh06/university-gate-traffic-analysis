"""Export directional line crossings from tracked CampusFlow boxes."""
import argparse
import csv
import json
import math
from pathlib import Path
from bisect import bisect_right


def line_at(frame, line, keyframes):
    if not keyframes:
        return line
    pos = bisect_right(keyframes, frame, key=lambda row: row["frame"])
    a = keyframes[max(0, pos-1)]
    b = keyframes[min(pos, len(keyframes)-1)]
    weight = (frame-a["frame"])/(b["frame"]-a["frame"]) if a is not b else 0
    return [x+(y-x)*weight for x,y in zip(a["line"],b["line"],strict=True)]


def crossings(rows, line, margin, max_gap, keyframes=None):
    if line[:2] == line[2:] or margin <= 0 or max_gap < 1:
        raise ValueError("Specify a nonzero line, positive margin and positive max gap")
    state = {}
    counted = set()
    if keyframes:
        margin = max(16,margin)
    for row in rows:
        frame = row["frame_idx"]
        x0, y0, x1, y1 = line_at(frame,line,keyframes)
        dx, dy = x1-x0, y1-y0
        length = math.hypot(dx,dy)
        if not length:
            state.clear()
            continue
        for box in row["detections"]:
            if not box["assigned"]:
                continue
            identity = box["class"], box["track_id"]
            left, _, right, y = box["xyxy"]
            x = (left+right)/2
            distance = (dx*(y-y0)-dy*(x-x0))/length
            if abs(distance) < margin:
                continue
            side = 1 if distance > 0 else -1
            previous = state.get(identity)
            state[identity] = side, frame, x, y, distance
            if previous is None or previous[0] == side or frame-previous[1] > max_gap:
                continue
            _, old_frame, old_x, old_y, old_distance = previous
            t = old_distance/(old_distance-distance)
            cross_x, cross_y = old_x+t*(x-old_x), old_y+t*(y-old_y)
            event_frame = old_frame+t*(frame-old_frame)
            ax, ay, bx, by = line_at(event_frame,line,keyframes)
            vx, vy = bx-ax, by-ay
            denominator = vx*vx+vy*vy
            if not denominator:
                continue
            projection = ((cross_x-ax)*vx+(cross_y-ay)*vy)/denominator
            if 0 <= projection <= 1:
                crossing_key = (*identity,side)
                if keyframes and crossing_key in counted:
                    continue
                if keyframes:
                    counted.add(crossing_key)
                yield dict(category=identity[0], track_id=identity[1],
                           direction="negative_to_positive" if side > 0 else "positive_to_negative",
                           frame=round(event_frame, 3), x=round(cross_x, 2), y=round(cross_y, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--line", type=float, nargs=4, required=True)
    parser.add_argument("--margin", type=float, default=8)
    parser.add_argument("--max-gap", type=int, default=10)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8") as source:
        events = list(crossings(map(json.loads, source), args.line, args.margin, args.max_gap))
    with args.output.open("x", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, ("category","track_id","direction","frame","x","y"))
        writer.writeheader()
        writer.writerows(events)
    print(f"Exported {len(events)} crossings")


if __name__ == "__main__":
    main()
