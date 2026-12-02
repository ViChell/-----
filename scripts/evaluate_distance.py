"""Distance-binned evaluation on the held-out clips.

Distance is estimated with a pinhole model from the box size:
    d = f_px * S / s_px,   f_px = (long_side_px / 2) / tan(FOV_long / 2)
where s_px is a box side in pixels, S the physical size assumed for that side and
FOV_long the field of view along the long side of the frame (default 73.7 deg, a
24 mm-equivalent lens, typical for DJI drones). The reference side depends on how the
clip shows vehicles:
- Pexels 32179597 is shot straight down, so the longer box side is the vehicle length,
  S = 4.5 m (a typical car).
- Mixkit 41389 looks along the road, so vehicles are seen end-on and their length is
  foreshortened. The box width is the vehicle width, S = 1.8 m (a typical car).
Trucks and buses are larger than a car, so they are estimated closer than they are;
motorcycles are estimated farther away.

Ground-truth boxes are binned by their own distance. True positives count in the bin of
the matched ground-truth box; false positives in the bin of the predicted box. Boxes
estimated beyond 400 m are outside both bins: they are ignored, and predictions matched
to them are ignored too.

Metrics follow the task definitions, evaluated on frames sampled at 1 frame per second:
    recall    = TP / (TP + FN)
    precision = TP / (TP + FP)
    FP/min    = FP * 60 / N_frames
    time to first detection: for each vehicle track, seconds from its first labelled frame
    to the first frame in which it is detected (1 s resolution). Tracks are binned by
    their distance in the first labelled frame.
mAP@0.5 is computed over both bins together (all-point interpolated AP, one class).

The confidence threshold is read from weights/compact_threshold.json, chosen on the
development frames before this script was run on the held-out clips (rule 1).
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLIPS = {
    "pexels_32179597": {
        "frames": ROOT / "evaluation" / "frames_1fps",
        "gt": ROOT / "evaluation" / "labels_gt",
        "size": (2160, 3840),
        "ref_side": "long", "ref_m": 4.5,
        "description": "Pexels 32179597, top-down urban road (task's held-out clip)",
    },
    "mixkit_41389": {
        "frames": ROOT / "evaluation" / "far_clip" / "frames_1fps",
        "gt": ROOT / "evaluation" / "far_clip" / "labels_gt",
        "size": (3840, 2160),
        "ref_side": "width", "ref_m": 1.8,
        "description": "Mixkit 41389, oblique highway view (added for the 200-400 m bin, rule 4)",
    },
}
BINS = [(0.0, 200.0), (200.0, 400.0)]
BIN_NAMES = ["0-200 m", "200-400 m"]
MIN_IOU = 0.5


def read_boxes(path, with_conf=False):
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split()
        if not parts:
            continue
        cx, cy, w, h = map(float, parts[1:5])
        conf = float(parts[5]) if with_conf and len(parts) > 5 else 1.0
        boxes.append({"xyxy": (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), "w": w, "h": h, "conf": conf})
    return boxes


def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def distance(box, cfg, fov_deg, ref_scale=1.0):
    width, height = cfg["size"]
    w_px, h_px = box["w"] * width, box["h"] * height
    s_px = max(w_px, h_px) if cfg["ref_side"] == "long" else w_px
    f_px = (max(width, height) / 2) / math.tan(math.radians(fov_deg) / 2)
    return f_px * cfg["ref_m"] * ref_scale / max(s_px, 1e-6)


def bin_index(d):
    for i, (lo, hi) in enumerate(BINS):
        if lo <= d < hi:
            return i
    return None  # beyond 400 m


def match(preds, gts):
    """Greedy matching by confidence. Returns {pred_index: gt_index}."""
    pairs, used = {}, set()
    for pi in sorted(range(len(preds)), key=lambda i: -preds[i]["conf"]):
        best, best_iou = None, MIN_IOU
        for gi, gt in enumerate(gts):
            if gi in used:
                continue
            overlap = iou(preds[pi]["xyxy"], gt["xyxy"])
            if overlap >= best_iou:
                best, best_iou = gi, overlap
        if best is not None:
            pairs[pi] = best
            used.add(best)
    return pairs


def average_precision(scored, n_gt):
    """scored: list of (conf, is_tp). All-point interpolated AP."""
    if n_gt == 0:
        return float("nan")
    scored = sorted(scored, key=lambda x: -x[0])
    tp = fp = 0
    recalls, precisions = [], []
    for _, is_tp in scored:
        tp += is_tp
        fp += not is_tp
        recalls.append(tp / n_gt)
        precisions.append(tp / (tp + fp))
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    ap, prev_r = 0.0, 0.0
    for r, p in zip(recalls, precisions):
        ap += (r - prev_r) * p
        prev_r = r
    return ap


def load_tracks(path):
    tracks = {}
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                tracks[(row["clip"], row["frame_id"], int(row["box"]))] = row["track_id"]
    return tracks


def evaluate(pred_root, conf_thr, fov, ref_scale, tracks):
    stats = {i: {"tp": 0, "fp": 0, "fn": 0, "gt": 0} for i in range(len(BINS))}
    ignored_gt = 0
    ignored_fp = 0
    n_frames = 0
    ap_scored, ap_gt = [], 0
    first_seen, first_hit = {}, {}
    per_clip = {}
    for clip, cfg in CLIPS.items():
        clip_stats = {i: {"tp": 0, "fp": 0, "fn": 0, "gt": 0} for i in range(len(BINS))}
        gt_files = sorted(cfg["gt"].glob("*.txt"))
        gt_files = [p for p in gt_files if p.name != "classes.txt"]
        for gt_path in gt_files:
            frame_id = gt_path.stem
            t = int(frame_id.split("_")[-1])  # frames are sampled at 1 fps: index = seconds
            n_frames += 1
            gts = read_boxes(gt_path)
            preds_all = read_boxes(Path(pred_root) / clip / f"{frame_id}.txt", with_conf=True)
            for g in gts:
                g["bin"] = bin_index(distance(g, cfg, fov, ref_scale))
            # mAP over both bins: every prediction, ignore boxes beyond 400 m.
            pairs_all = match(preds_all, gts)
            for pi, p in enumerate(preds_all):
                if pi in pairs_all:
                    if gts[pairs_all[pi]]["bin"] is None:
                        continue
                    ap_scored.append((p["conf"], True))
                elif bin_index(distance(p, cfg, fov, ref_scale)) is not None:
                    ap_scored.append((p["conf"], False))
            ap_gt += sum(g["bin"] is not None for g in gts)
            # Thresholded metrics.
            preds = [p for p in preds_all if p["conf"] >= conf_thr]
            pairs = match(preds, gts)
            matched_gt = set(pairs.values())
            for gi, g in enumerate(gts):
                if g["bin"] is None:
                    ignored_gt += 1
                    continue
                for s in (stats, clip_stats):
                    s[g["bin"]]["gt"] += 1
                    s[g["bin"]]["tp" if gi in matched_gt else "fn"] += 1
                key = tracks.get((clip, frame_id, gi + 1))
                if key is not None:
                    track = (clip, key)
                    if track not in first_seen:
                        first_seen[track] = (t, g["bin"])
                    if gi in matched_gt and track not in first_hit:
                        first_hit[track] = t
            for pi, p in enumerate(preds):
                if pi in pairs:
                    continue
                b = bin_index(distance(p, cfg, fov, ref_scale))
                if b is None:
                    ignored_fp += 1
                    continue
                for s in (stats, clip_stats):
                    s[b]["fp"] += 1
        per_clip[clip] = {"frames": len(gt_files), "bins": clip_stats}

    ttfd = defaultdict(list)
    missed = defaultdict(int)
    for track, (t0, b) in first_seen.items():
        if track in first_hit:
            ttfd[b].append(first_hit[track] - t0)
        else:
            missed[b] += 1
    return {
        "stats": stats, "n_frames": n_frames, "ignored_gt": ignored_gt, "ignored_fp": ignored_fp,
        "map50": average_precision(ap_scored, ap_gt), "ap_gt": ap_gt,
        "ttfd": ttfd, "missed": missed, "per_clip": per_clip,
    }


def ratio(a, b):
    return a / b if b else float("nan")


def fmt(x, digits=2):
    return "n/a" if x != x else f"{x:.{digits}f}"


def median(values):
    v = sorted(values)
    if not v:
        return float("nan")
    m = len(v) // 2
    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True, help="Folder with predictions: <pred>/<clip>/<frame>.txt")
    parser.add_argument("--threshold-file", default=str(ROOT / "weights" / "compact_threshold.json"))
    parser.add_argument("--fov", type=float, default=73.7)
    parser.add_argument("--ref-scale", type=float, default=1.0, help="Multiplier for the assumed vehicle size")
    parser.add_argument("--out", default=str(ROOT / "evaluation" / "distance_metrics.json"))
    args = parser.parse_args()

    conf_thr = json.loads(Path(args.threshold_file).read_text(encoding="utf-8"))["conf"]
    tracks = load_tracks(ROOT / "evaluation" / "tracks_gt.csv")
    r = evaluate(args.pred, conf_thr, args.fov, args.ref_scale, tracks)

    # Frames per clip are needed for FP/min per bin: all evaluated frames count.
    rows = []
    for i, name in enumerate(BIN_NAMES):
        s = r["stats"][i]
        times = r["ttfd"][i]
        rows.append({
            "bin": name,
            "gt": s["gt"], "tp": s["tp"], "fp": s["fp"], "fn": s["fn"],
            "recall": ratio(s["tp"], s["tp"] + s["fn"]),
            "precision": ratio(s["tp"], s["tp"] + s["fp"]),
            "fp_per_min": s["fp"] * 60 / r["n_frames"],
            "ttfd_median_s": median(times),
            "ttfd_mean_s": ratio(sum(times), len(times)),
            "tracks": len(times) + r["missed"][i],
            "tracks_detected": len(times),
        })

    print(f"Confidence threshold (chosen on development frames): {conf_thr}")
    print(f"Frames evaluated: {r['n_frames']} (1 fps); GT boxes beyond 400 m ignored: {r['ignored_gt']}; "
          f"FP beyond 400 m ignored: {r['ignored_fp']}")
    print(f"| Metric | {BIN_NAMES[0]} | {BIN_NAMES[1]} |")
    print("|---|---:|---:|")
    print("| Recall TP/(TP+FN) | " + " | ".join(f"{fmt(x['recall'])} ({x['tp']}/{x['gt']})" for x in rows) + " |")
    print("| Precision TP/(TP+FP) | " + " | ".join(f"{fmt(x['precision'])} ({x['tp']}/{x['tp'] + x['fp']})" for x in rows) + " |")
    print("| False positives per minute | " + " | ".join(fmt(x["fp_per_min"], 1) for x in rows) + " |")
    print("| Time to first detection, s (median; detected/tracks) | " + " | ".join(
        f"{fmt(x['ttfd_median_s'], 1)} ({x['tracks_detected']}/{x['tracks']})" for x in rows) + " |")
    print(f"mAP@0.5, both bins together: {fmt(r['map50'], 3)} over {r['ap_gt']} GT boxes")
    for clip, c in r["per_clip"].items():
        parts = []
        for i, name in enumerate(BIN_NAMES):
            s = c["bins"][i]
            parts.append(f"{name}: GT={s['gt']} TP={s['tp']} FP={s['fp']} FN={s['fn']}")
        print(f"  {clip} ({c['frames']} frames): " + "; ".join(parts))

    out = {
        "confidence_threshold": conf_thr, "fov_deg": args.fov, "ref_scale": args.ref_scale,
        "reference": {k: f"{v['ref_side']} box side = {v['ref_m']} m" for k, v in CLIPS.items()},
        "frames": r["n_frames"], "ignored_gt_beyond_400m": r["ignored_gt"],
        "ignored_fp_beyond_400m": r["ignored_fp"], "map50_both_bins": r["map50"],
        "bins": rows,
        "per_clip": {k: {"frames": v["frames"], "bins": {BIN_NAMES[i]: v["bins"][i] for i in v["bins"]}}
                     for k, v in r["per_clip"].items()},
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Sensitivity of the ground-truth binning to the two assumptions.
    print("Sensitivity of ground-truth binning (boxes per bin; boxes that change bin vs. default):")
    base = {}
    variants = [(args.fov, args.ref_scale), (65.0, args.ref_scale), (84.0, args.ref_scale),
                (args.fov, args.ref_scale * 0.89), (args.fov, args.ref_scale * 1.11)]
    for fov, ref_scale in variants:
        counts = [0, 0, 0]
        changed = 0
        for clip, cfg in CLIPS.items():
            for gt_path in cfg["gt"].glob("*.txt"):
                if gt_path.name == "classes.txt":
                    continue
                for k, g in enumerate(read_boxes(gt_path)):
                    b = bin_index(distance(g, cfg, fov, ref_scale))
                    counts[2 if b is None else b] += 1
                    key = (clip, gt_path.stem, k)
                    if (fov, ref_scale) == variants[0]:
                        base[key] = b
                    elif base.get(key, b) != b:
                        changed += 1
        print(f"  FOV {fov:5.1f} deg, vehicle size x{ref_scale:.2f}: 0-200 m={counts[0]}, 200-400 m={counts[1]}, "
              f">400 m={counts[2]}, changed={changed}")


if __name__ == "__main__":
    main()
