"""Choose the compact checkpoint and confidence threshold on development frames only (rule 1).

Development frames are the 24 labelled frames of clips A-D: 21 training frames and the three
validation frames of clip A. The held-out clips are not read.

For every saved checkpoint of the training run (epochN.pt every 10 epochs, best.pt, last.pt)
the script predicts on these frames and computes AP@0.5 with the same matching as the held-out
evaluation. It keeps the checkpoint with the highest AP@0.5 over all 24 frames. The confidence
threshold is the one that maximises F1 on the same frames. The decision is written to
weights/compact_threshold.json and the checkpoint is copied to weights/compact_yolo11_437k.pt.

Why not clip A alone. The first version of this script used only clip A. After training,
AP@0.5 on clip A was at most 0.035 for every checkpoint (vehicles there are 8-13 px long at
image size 1280), while on the training frames it was 0.73 for the checkpoint clip A ranked
first and 0.81 for the last one. Clip A therefore cannot rank checkpoints, and the threshold that maximised F1 on it (0.06) gave about 117 false positives
per frame on the training frames. The rule was changed before the model was run on any
held-out frame. Scores on clip A alone are still reported. The cost: 21 of the 24 frames were
seen in training, so the choice favours later checkpoints and the threshold is optimistic.
"""
import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

from evaluate_distance import average_precision, match, read_boxes

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset_v1"


def predict_split(model, split, imgsz):
    """Return [(predictions, ground truth)] for every frame of dataset_v1/images/<split>."""
    frames = []
    for image in sorted((DATA / "images" / split).glob("*.jpg")):
        result = model.predict(str(image), imgsz=imgsz, conf=0.001, max_det=300, device="cpu", verbose=False)[0]
        preds = [{"xyxy": tuple(b), "conf": c} for b, c in zip(result.boxes.xyxyn.tolist(), result.boxes.conf.tolist())]
        frames.append((preds, read_boxes(DATA / "labels" / split / f"{image.stem}.txt")))
    return frames


def ap50(frames):
    scored, n_gt = [], 0
    for preds, gts in frames:
        pairs = match(preds, gts)
        scored += [(p["conf"], i in pairs) for i, p in enumerate(preds)]
        n_gt += len(gts)
    return average_precision(scored, n_gt)


def best_threshold(frames):
    """Return (f1, threshold, precision, recall) for the threshold with the highest F1."""
    n_gt = sum(len(gts) for _, gts in frames)
    best = (0.0, 0.25, 0.0, 0.0)
    for thr in [x / 100 for x in range(1, 96)]:
        tp = fp = 0
        for preds, gts in frames:
            kept = [p for p in preds if p["conf"] >= thr]
            pairs = match(kept, gts)
            tp += len(pairs)
            fp += len(kept) - len(pairs)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / n_gt if n_gt else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best[0]:
            best = (f1, thr, precision, recall)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=str(ROOT / "runs" / "detect" / "runs" / "compact" / "yolo11_vehicle_437k_1280"))
    parser.add_argument("--imgsz", type=int, default=1280)
    args = parser.parse_args()

    weights_dir = Path(args.run) / "weights"
    results = []
    for weights in sorted(weights_dir.glob("*.pt")):
        model = YOLO(str(weights))
        train = predict_split(model, "train", args.imgsz)
        val = predict_split(model, "val", args.imgsz)
        f1, thr, precision, recall = best_threshold(train + val)
        results.append({"checkpoint": weights.name, "dev_ap50": ap50(train + val), "dev_f1": f1, "conf": thr,
                        "dev_precision": precision, "dev_recall": recall,
                        "train_ap50": ap50(train), "clip_a_ap50": ap50(val),
                        "clip_a_best_f1_conf": best_threshold(val)[1]})
        r = results[-1]
        print(f"{weights.name:12s} dev AP50={r['dev_ap50']:.3f} (train {r['train_ap50']:.3f}, clip A "
              f"{r['clip_a_ap50']:.3f})  best F1={f1:.3f} at conf={thr:.2f} (P={precision:.3f}, R={recall:.3f})",
              flush=True)

    chosen = dict(max(results, key=lambda r: (r["dev_ap50"], r["dev_f1"])))
    target = ROOT / "weights" / "compact_yolo11_437k.pt"
    shutil.copyfile(weights_dir / chosen["checkpoint"], target)
    chosen["parameters"] = sum(p.numel() for p in YOLO(str(target)).model.parameters())
    chosen["source_run"] = str(Path(args.run).relative_to(ROOT)).replace("\\", "/")
    chosen["imgsz"] = args.imgsz
    chosen["selected_on"] = ("24 development frames: 21 training (clips B, C, D) and 3 validation (clip A); "
                             "held-out clips not used")
    (ROOT / "weights" / "compact_threshold.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    (ROOT / "weights" / "compact_selection.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Chosen:", json.dumps(chosen, indent=2))


if __name__ == "__main__":
    main()
