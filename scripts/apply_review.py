"""Build reviewed ground-truth labels from model pre-labels and recorded review decisions.

    reviewed labels = pre-labels (model)  -  removed boxes  +  added boxes  (with adjusted boxes replaced)

The decisions file is JSON: {"<frame_id>": {"remove": [line numbers in the pre-label file, 1-based],
"add": [[cx, cy, w, h] in source pixels, ...], "adjust": {"<line number>": [cx, cy, w, h] in pixels}}}.
Only frames listed in the decisions file are written, so labels reviewed elsewhere are not touched.
A per-frame log with the number of initial, added, removed and adjusted boxes is saved as CSV.

Example:
  python scripts/apply_review.py --prelabels evaluation/far_clip/prelabels \
      --frames evaluation/far_clip/frames_1fps --decisions evaluation/far_clip/review_decisions.json \
      --out evaluation/far_clip/labels_gt --log evaluation/far_clip/review_log.csv
"""
import argparse
import csv
import json
from pathlib import Path

from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prelabels", required=True)
    parser.add_argument("--frames", required=True)
    parser.add_argument("--decisions", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--log", required=True)
    args = parser.parse_args()

    decisions = json.loads(Path(args.decisions).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for frame_id in sorted(decisions):
        decision = decisions[frame_id]
        with Image.open(Path(args.frames) / f"{frame_id}.jpg") as image:
            width, height = image.size
        prelabel = Path(args.prelabels) / f"{frame_id}.txt"
        lines = [l.split()[:5] for l in prelabel.read_text(encoding="utf-8").splitlines() if l.strip()] \
            if prelabel.exists() else []
        remove = set(decision.get("remove", []))
        adjust = {int(k): v for k, v in decision.get("adjust", {}).items()}
        unknown = [i for i in list(remove) + list(adjust) if not 1 <= i <= len(lines)]
        if unknown or remove & set(adjust):
            raise ValueError(f"{frame_id}: bad line numbers in decisions: {unknown or remove & set(adjust)}")

        def norm(box):
            cx, cy, w, h = box
            return ["0", f"{cx / width:.6f}", f"{cy / height:.6f}", f"{w / width:.6f}", f"{h / height:.6f}"]

        final = []
        for number, parts in enumerate(lines, 1):
            if number in remove:
                continue
            final.append(norm(adjust[number]) if number in adjust else ["0"] + parts[1:5])
        final += [norm(box) for box in decision.get("add", [])]
        (out / f"{frame_id}.txt").write_text("".join(" ".join(p) + "\n" for p in final), encoding="utf-8")
        rows.append({"frame_id": frame_id, "initial": len(lines), "added": len(decision.get("add", [])),
                     "removed": len(remove), "box_adjusted": len(adjust), "final": len(final)})

    with Path(args.log).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame_id", "initial", "added", "removed", "box_adjusted", "final"])
        writer.writeheader()
        writer.writerows(rows)
    total = {k: sum(r[k] for r in rows) for k in ("initial", "added", "removed", "box_adjusted", "final")}
    print(f"{len(rows)} frames: {total}")


if __name__ == "__main__":
    main()
