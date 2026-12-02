"""Choose the compact checkpoint and confidence threshold on validation clip A only (rule 1).

For every saved checkpoint of the training run (epochN.pt every 10 epochs, best.pt, last.pt)
the script predicts on the three validation frames from clip A, computes AP@0.5 with the
same matching as the held-out evaluation, and keeps the checkpoint with the highest AP@0.5.
The confidence threshold is the one that maximises F1 on the same frames. The decision is
written to weights/compact_threshold.json and the checkpoint is copied to
weights/compact_yolo11_437k.pt. The held-out clips are not read.
"""
import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

from evaluate_distance import average_precision, match, read_boxes

ROOT = Path(__file__).resolve().parents[1]
VAL_IMAGES = ROOT / "dataset_v1" / "images" / "val"
VAL_LABELS = ROOT / "dataset_v1" / "labels" / "val"


def val_predictions(weights, imgsz):
    model = YOLO(str(weights))
    frames = []
    for image in sorted(VAL_IMAGES.glob("*.jpg")):
        result = model.predict(str(image), imgsz=imgsz, conf=0.001, max_det=300, device="cpu", verbose=False)[0]
        preds = [{"xyxy": tuple(b), "conf": c} for b, c in zip(result.boxes.xyxyn.tolist(), result.boxes.conf.tolist())]
        frames.append((preds, read_boxes(VAL_LABELS / f"{image.stem}.txt")))
    return frames


def scores(frames):
    scored, n_gt = [], 0
    for preds, gts in frames:
        pairs = match(preds, gts)
        scored += [(p["conf"], i in pairs) for i, p in enumerate(preds)]
        n_gt += len(gts)
    ap = average_precision(scored, n_gt)
    best = (0.0, 0.25, 0.0, 0.0)  # f1, threshold, precision, recall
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
    return ap, best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=str(ROOT / "runs" / "detect" / "runs" / "compact" / "yolo11_vehicle_437k_1280"))
    parser.add_argument("--imgsz", type=int, default=1280)
    args = parser.parse_args()

    weights_dir = Path(args.run) / "weights"
    candidates = sorted(weights_dir.glob("*.pt"))
    results = []
    for weights in candidates:
        ap, (f1, thr, precision, recall) = scores(val_predictions(weights, args.imgsz))
        results.append({"checkpoint": weights.name, "val_ap50": ap, "val_f1": f1, "conf": thr,
                        "val_precision": precision, "val_recall": recall})
        print(f"{weights.name:14s} AP50={ap:.4f}  best F1={f1:.3f} at conf={thr:.2f} "
              f"(P={precision:.3f}, R={recall:.3f})", flush=True)

    chosen = max(results, key=lambda r: (r["val_ap50"], r["val_f1"]))
    target = ROOT / "weights" / "compact_yolo11_437k.pt"
    shutil.copyfile(weights_dir / chosen["checkpoint"], target)
    model = YOLO(str(target)).model
    chosen["parameters"] = sum(p.numel() for p in model.parameters())
    chosen["source_run"] = str(Path(args.run).relative_to(ROOT)).replace("\\", "/")
    chosen["imgsz"] = args.imgsz
    chosen["selected_on"] = "validation clip A (8968356), 3 frames; held-out clips not used"
    (ROOT / "weights" / "compact_threshold.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    (ROOT / "weights" / "compact_selection.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Chosen:", json.dumps(chosen, indent=2))


if __name__ == "__main__":
    main()
