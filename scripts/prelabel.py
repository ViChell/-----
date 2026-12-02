"""Generate initial vehicle labels with a large COCO detector (rule 2: labels start from a model).

COCO classes car, motorcycle, bus and truck are mapped to the single class `vehicle` (0).
Frames can be split into overlapping tiles so that small, distant vehicles are seen at
native resolution; detections from all tiles (and the optional full-frame pass) are merged
with class-agnostic NMS. Output: one YOLO .txt per image with the confidence as a 6th
column, so reviewed labels can be compared with the original predictions.

Examples:
  python scripts/prelabel.py --model rtdetr-x.pt --imgsz 1280 --images evaluation/frames_1fps --out evaluation/prelabels
  python scripts/prelabel.py --model yolo11x.pt --tile 1280 --imgsz 1280 --images evaluation/far_clip/frames_1fps --out evaluation/far_clip/prelabels
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import torch  # noqa: E402
import torchvision  # noqa: E402
from PIL import Image  # noqa: E402
from ultralytics import YOLO, RTDETR  # noqa: E402

COCO_VEHICLES = {2, 3, 5, 7}  # car, motorcycle, bus, truck


def tiles(width, height, size, overlap):
    if size <= 0 or (width <= size and height <= size):
        return []
    step = int(size * (1 - overlap))
    xs = list(range(0, max(width - size, 0) + 1, step))
    ys = list(range(0, max(height - size, 0) + 1, step))
    if xs[-1] + size < width:
        xs.append(width - size)
    if ys[-1] + size < height:
        ys.append(height - size)
    return [(x, y, min(x + size, width), min(y + size, height)) for y in ys for x in xs]


def detect(model, image, imgsz, conf, offset=(0, 0)):
    result = model.predict(image, imgsz=imgsz, conf=conf, device="cpu", verbose=False)[0]
    boxes, scores = [], []
    for cls, score, box in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                               result.boxes.xyxy.tolist()):
        if int(cls) in COCO_VEHICLES:
            x1, y1, x2, y2 = box
            boxes.append([x1 + offset[0], y1 + offset[1], x2 + offset[0], y2 + offset[1]])
            scores.append(score)
    return boxes, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="rtdetr-x.pt")
    parser.add_argument("--images", required=True, help="Folder with .jpg frames")
    parser.add_argument("--out", required=True)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--tile", type=int, default=0, help="Tile size in source pixels; 0 = full frame only")
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--no-full", action="store_true", help="Skip the full-frame pass when tiling")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--only", nargs="*", help="Optional list of image stems to process")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    model = RTDETR(args.model) if "rtdetr" in Path(args.model).name else YOLO(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    paths = sorted(Path(args.images).glob("*.jpg"))
    if args.only:
        paths = [p for p in paths if p.stem in set(args.only)]
    for path in paths:
        image = Image.open(path).convert("RGB")
        width, height = image.size
        boxes, scores = [], []
        regions = tiles(width, height, args.tile, args.overlap)
        if not regions or not args.no_full:
            b, s = detect(model, image, args.imgsz, args.conf)
            boxes += b
            scores += s
        for x1, y1, x2, y2 in regions:
            b, s = detect(model, image.crop((x1, y1, x2, y2)), args.imgsz, args.conf, (x1, y1))
            boxes += b
            scores += s
        lines = []
        if boxes:
            keep = torchvision.ops.nms(torch.tensor(boxes), torch.tensor(scores), args.nms_iou)
            for i in keep.tolist():
                x1, y1, x2, y2 = boxes[i]
                lines.append(f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                             f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f} {scores[i]:.4f}")
        (out / f"{path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        print(f"{path.stem}: {len(lines)} boxes", flush=True)


if __name__ == "__main__":
    main()
