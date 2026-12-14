"""Merge rider detections into a motorcycle for visualization and flow counting."""
from collections import defaultdict
from math import hypot


def center(box):
    x, y, u, v = box["xyxy"]
    return (x + u) / 2, (y + v) / 2


def track_id(box):
    value = box.get("track_id")
    return value if box.get("assigned") and isinstance(value, int) and value >= 0 else None


def seat_score(person, bike):
    x, y, u, v = person["xyxy"]
    a, b, c, d = bike["xyxy"]
    width, height, person_height = c - a, d - b, v - y
    if min(width, height, person_height, u - x) <= 0:
        return None
    cx = (x + u) / 2
    overlap = max(0, min(u, c) - max(x, a)) / min(u - x, width)
    seat = (v - b) / height
    if not (a + .04 * width <= cx <= c - .04 * width and overlap >= .60
            and -.12 <= seat <= .78 and y < b + .25 * height
            and .4 <= person_height / height <= 3):
        return None
    return overlap - .35 * abs(seat - .40) - .15 * abs(cx - (a + c) / 2) / width


def agrees_with_motion(earlier, current):
    person, bike = current
    old_person, old_bike = earlier
    px, py = center(person)
    bx, by = center(bike)
    opx, opy = center(old_person)
    obx, oby = center(old_bike)
    ux, uy, vx, vy = px - opx, py - opy, bx - obx, by - oby
    pm, bm = hypot(ux, uy), hypot(vx, vy)
    height = bike["xyxy"][3] - bike["xyxy"][1]
    return (min(pm, bm) >= max(3, .10 * height)
            and ux * vx + uy * vy >= .75 * pm * bm
            and hypot(ux - vx, uy - vy) <= max(4, .28 * height, .45 * bm))


def fuse(rows):
    """Keep bike identity and ground anchor. Add a separate union box for display."""
    observations = defaultdict(dict)
    for index, row in enumerate(rows):
        people = [b for b in row["detections"] if b["class"] == "person" and track_id(b) is not None]
        bikes = [b for b in row["detections"] if b["class"] == "motorcycle" and track_id(b) is not None]
        for person in people:
            candidates = [(score, bike) for bike in bikes
                          if (score := seat_score(person, bike)) is not None]
            candidates.sort(key=lambda item: item[0], reverse=True)
            if not candidates or (len(candidates) > 1 and candidates[0][0] - candidates[1][0] < .12):
                continue
            bike = candidates[0][1]
            observations[track_id(person), track_id(bike)][index] = person, bike

    riders = defaultdict(list)
    for (person_id, bike_id), matches in observations.items():
        streaks = []
        for frame in matches:
            if not streaks or frame - streaks[-1][-1] > 2:
                streaks.append([])
            streaks[-1].append(frame)
        for frames in streaks:
            if len(frames) < 5:
                continue
            evidence = [i for i in frames
                        if any(j in matches and j >= frames[0] and agrees_with_motion(matches[j], matches[i])
                               for j in range(i - 7, i - 2))]
            if len(evidence) < 2:
                continue
            for i in frames:
                if evidence[0] - 10 <= i <= evidence[-1] + 10:
                    riders[i, bike_id].append(person_id)

    result = []
    for i, row in enumerate(rows):
        boxes = row["detections"]
        by_person = {track_id(b): b for b in boxes if b["class"] == "person" and track_id(b) is not None}
        hidden = {pid for b in boxes if b["class"] == "motorcycle" for pid in riders.get((i, track_id(b)), ())}
        merged = []
        for box in boxes:
            if box["class"] == "person" and track_id(box) in hidden:
                continue
            ids = riders.get((i, track_id(box))) if box["class"] == "motorcycle" else None
            if ids:
                coords = [box["xyxy"], *(by_person[pid]["xyxy"] for pid in ids)]
                box = dict(box, rider_ids=ids, display_xyxy=[
                    min(b[0] for b in coords), min(b[1] for b in coords),
                    max(b[2] for b in coords), max(b[3] for b in coords),
                ])
            merged.append(box)
        result.append(dict(row, detections=merged))
    return result
