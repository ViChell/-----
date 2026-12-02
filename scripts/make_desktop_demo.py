import csv
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "evaluation"
OUT = ROOT / "examples" / "desktop_baseline"
WEIGHTS = ROOT / "weights" / "desktop_yolo11s_3e.pt"
PANEL = (432, 768)


def draw_panel(image, boxes, color, title):
    panel = Image.new("RGB", (PANEL[0], PANEL[1] + 40), "white")
    panel.paste(ImageOps.contain(image, PANEL), (0, 40))
    draw = ImageDraw.Draw(panel)
    draw.text((10, 12), title, fill="black")
    for x1, y1, x2, y2 in boxes:
        draw.rectangle(
            (x1 * PANEL[0], 40 + y1 * PANEL[1],
             x2 * PANEL[0], 40 + y2 * PANEL[1]),
            outline=color, width=2,
        )
    return panel


def read_labels(path):
    boxes = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            _, x, y, w, h = map(float, line.split())
            boxes.append((x - w/2, y - h/2, x + w/2, y + h/2))
    return boxes


def main():
    with (EVAL / "reviewed_frames.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda row: int(row["time_seconds"]))

    OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(WEIGHTS)
    video_path = OUT / "reviewed_frames.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
        1.0, (2 * PANEL[0], PANEL[1] + 40),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create {video_path}")

    try:
        for row in rows:
            frame_id = row["frame_id"]
            path = EVAL / "frames_1fps" / f"{frame_id}.jpg"
            gt = read_labels(EVAL / "labels_gt" / f"{frame_id}.txt")
            result = model.predict(
                str(path), imgsz=640, conf=0.25, device="cpu", verbose=False
            )[0]
            pred = result.boxes.xyxyn.tolist()
            with Image.open(path) as image:
                left = draw_panel(image, gt, "lime", f"{row['time_seconds']} s | Ground truth: {len(gt)}")
                right = draw_panel(image, pred, "red", f"Desktop YOLO11s: {len(pred)} | conf >= 0.25")

            comparison = Image.new("RGB", (left.width * 2, left.height))
            comparison.paste(left, (0, 0))
            comparison.paste(right, (left.width, 0))
            jpg = OUT / f"{frame_id}.jpg"
            comparison.save(jpg, quality=92)
            writer.write(cv2.imread(str(jpg)) if str(jpg).isascii()
                         else cv2.cvtColor(__import__("numpy").asarray(comparison), cv2.COLOR_RGB2BGR))
            print(f"{frame_id}: GT={len(gt)}, predictions={len(pred)}")
    finally:
        writer.release()

    print(f"Saved: {video_path}")


if __name__ == "__main__":
    main()