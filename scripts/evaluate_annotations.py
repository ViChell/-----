from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "baseline" / "predictions"
REVIEWED = ROOT / "manual_review"
FRAME_IDS = ["8968356_0001", "8968356_0002", "8968356_0003"]


def read_boxes(path):
    boxes = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        fields = line.split()
        cx, cy, w, h = map(float, fields[1:5])
        confidence = float(fields[5]) if len(fields) == 6 else 1.0
        box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        boxes.append((confidence, box))
    return boxes


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


total_tp = total_fp = total_fn = 0

for frame_id in FRAME_IDS:
    predictions = read_boxes(PREDICTIONS / f"{frame_id}.txt")
    remaining = [box for _, box in read_boxes(REVIEWED / f"{frame_id}.txt")]
    tp = 0

    for _, box in sorted(predictions, key=lambda item: item[0], reverse=True):
        if not remaining:
            break
        best = max(range(len(remaining)), key=lambda i: iou(box, remaining[i]))
        if iou(box, remaining[best]) >= 0.5:
            tp += 1
            remaining.pop(best)

    fp = len(predictions) - tp
    fn = len(remaining)
    total_tp += tp
    total_fp += fp
    total_fn += fn
    print(f"{frame_id}: TP={tp} FP={fp} FN={fn}")

print(f"Total: TP={total_tp} FP={total_fp} FN={total_fn}")
if total_tp + total_fp:
    print(f"Precision: {total_tp / (total_tp + total_fp):.2%}")
if total_tp + total_fn:
    print(f"Recall:    {total_tp / (total_tp + total_fn):.2%}")