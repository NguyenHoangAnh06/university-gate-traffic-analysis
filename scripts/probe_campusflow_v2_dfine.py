"""Score D-FINE supplements specifically for small persons or motorcycles."""
import json
from collections import Counter, defaultdict

from audit_campusflow_v2_baseline import CACHE, OUTPUT, ROOT
from probe_campusflow_v2_small_tiles import score
from score_frozen_campusflow import box_size, row_from_counts


def main():
    root = ROOT / "next_e4/dfine"
    stats = defaultdict(Counter)
    done = 0
    for folder in ("location_1", "locations_3_7"):
        with (CACHE / folder / "rlivit_d1.jsonl").open(encoding="utf8") as a, (
            root / folder / "rlivit_d1.jsonl"
        ).open(encoding="utf8") as b:
            for left, right in zip(a, b, strict=True):
                base, extra = json.loads(left), json.loads(right)
                if any(base[k] != extra[k] for k in ("frame", "group", "truth")):
                    raise ValueError(f"Unpaired D-FINE frame: {base['frame']}")
                camera = folder if folder == "location_1" else base["group"]
                for focus in ("person", "motorcycle", "both"):
                    for maximum in ("small", "medium"):
                        detail = [
                            dict(p, **{"class": p["label"]}) for p in extra["predictions"]
                            if p["label"] in ("person", "motorcycle") and focus in ("both", p["label"])
                            and (box_size(p) == "small" or (maximum == "medium" and box_size(p) == "medium"))
                        ]
                        score(base, detail, (camera, focus, maximum), stats)
                done += 1
                if done % 100 == 0:
                    print(f"{done}/936", flush=True)
    if done != 936:
        raise ValueError(f"Unexpected frame count {done}")
    rows = [
        dict(row_from_counts(g, label, c), variant=v, focus=focus, size=size)
        for ((g,focus,size),v,label),c in sorted(stats.items())
    ]
    (OUTPUT / "dev_dfine_targeted.json").write_text(json.dumps(rows, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
