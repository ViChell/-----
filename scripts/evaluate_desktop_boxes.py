import csv
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "evaluation"
WEIGHTS = ROOT / "weights" / "desktop_yolo11s_3e.pt"
CONFIDENCE = 0.25
MIN_IOU = 0.50


def read_ground_truth(path):
    boxes = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        label, cx, cy, width, height = line.split()
        if label != "0":
            raise ValueError(f"Unexpected class in {path}: {label}")
        cx, cy, width, height = map(float, (cx, cy, width, height))
        boxes.append((
            cx - width / 2, cy - height / 2,
            cx + width / 2, cy + height / 2,
        ))
    return boxes


def iou(a, b):
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - overlap
    return overlap / union if union > 0 else 0.0


def count_matches(detections, ground_truth):
    remaining = list(ground_truth)
    tp = 0
    # Higher-confidence predictions get the first opportunity to match.
    for _, box in sorted(detections, key=lambda item: item[0], reverse=True):
        if not remaining:
            break
        overlaps = [iou(box, reference) for reference in remaining]
        best = max(range(len(overlaps)), key=overlaps.__getitem__)
        if overlaps[best] >= MIN_IOU:
            tp += 1
            remaining.pop(best)
    return tp


def main():
    with (EVAL / "desktop_counts.csv").open(encoding="utf-8-sig", newline="") as f:
        frames = list(csv.DictReader(f))

    model = YOLO(WEIGHTS)
    rows = []
    for frame in frames:
        frame_id = frame["frame_id"]
        ground_truth = read_ground_truth(EVAL / "labels_gt" / f"{frame_id}.txt")
        image = EVAL / "frames_1fps" / f"{frame_id}.jpg"
        result = model.predict(
            source=str(image), imgsz=640, conf=CONFIDENCE,
            device="cpu", verbose=False,
        )[0]

        # Both predictions and labels use normalized image coordinates.
        detections = list(zip(
            result.boxes.conf.tolist(),
            result.boxes.xyxyn.tolist(),
        ))
        if len(ground_truth) != int(frame["actual"]):
            raise ValueError(f"{frame_id}: ground truth differs from desktop_counts.csv")
        if len(detections) != int(frame["model_prediction"]):
            raise ValueError(f"{frame_id}: prediction count differs from the previous run")

        tp = count_matches(detections, ground_truth)
        rows.append({
            "frame_id": frame_id,
            "tp": tp,
            "fp": len(detections) - tp,
            "fn": len(ground_truth) - tp,
        })

    output = EVAL / "desktop_box_metrics.csv"
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame_id", "tp", "fp", "fn"])
        writer.writeheader()
        writer.writerows(rows)

    for row in rows:
        print(f"{row['frame_id']}: TP={row['tp']} FP={row['fp']} FN={row['fn']}")

    tp = sum(row["tp"] for row in rows)
    fp = sum(row["fp"] for row in rows)
    fn = sum(row["fn"] for row in rows)
    print(f"Total: TP={tp} FP={fp} FN={fn}")
    print(f"Precision: {tp / (tp + fp):.2%}")
    print(f"Recall:    {tp / (tp + fn):.2%}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()