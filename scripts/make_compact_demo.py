"""Demo of the compact detector on the held-out clips.

Writes, into examples/compact/:
- demo_<clip>.mp4: detector output on the source video (every `stride`-th frame, downscaled);
- <frame>.jpg: side-by-side panels, ground truth (green) vs. predictions (red), for the
  labelled 1 fps frames listed under "panels"; <frame>_crop.jpg is a strip of one panel.

The confidence threshold comes from weights/compact_threshold.json (chosen on development frames).
Run from anywhere: the script changes to the repository root so OpenCV gets ASCII paths.
"""
import json
import os
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
WEIGHTS = "weights/compact_yolo11_437k.pt"
OUT = Path("examples/compact")
VIDEOS = {
    "pexels_32179597": {"video": "13722965_2160_3840_30fps.mp4", "stride": 3,
                        "frames": "evaluation/frames_1fps", "gt": "evaluation/labels_gt",
                        "panels": ["eval_0000", "eval_0009", "eval_0015", "eval_0030"]},
    "mixkit_41389": {"video": "mixkit_41389_2160.mp4", "stride": 2,
                     "frames": "evaluation/far_clip/frames_1fps", "gt": "evaluation/far_clip/labels_gt",
                     "panels": ["far_0000", "far_0005", "far_0009"]},
}

CROPS = {"eval_0009": (770, 1180)}  # rows of the 1600 px wide panel


def draw(image, boxes, color, thickness):
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)


def predict(model, frame, conf, imgsz):
    result = model.predict(frame, imgsz=imgsz, conf=conf, device="cpu", verbose=False)[0]
    return result.boxes.xyxy.tolist()


def read_gt(path, width, height):
    boxes = []
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                _, x, y, w, h = map(float, line.split()[:5])
                boxes.append(((x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height))
    return boxes


def main():
    decision = json.loads(Path("weights/compact_threshold.json").read_text(encoding="utf-8"))
    conf, imgsz = decision["conf"], decision.get("imgsz", 1280)
    model = YOLO(WEIGHTS)
    OUT.mkdir(parents=True, exist_ok=True)

    for name, cfg in VIDEOS.items():
        capture = cv2.VideoCapture(cfg["video"])
        if not capture.isOpened():
            print(f"Skipping {name}: cannot open {cfg['video']}")
            continue
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        scale = 1280 / max(width, height)
        size = (int(width * scale) // 2 * 2, int(height * scale) // 2 * 2)
        writer = cv2.VideoWriter(str(OUT / f"demo_{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps / cfg["stride"], size)
        index = written = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % cfg["stride"] == 0:
                boxes = predict(model, frame, conf, imgsz)
                draw(frame, boxes, (0, 0, 255), 6)
                small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                cv2.putText(small, f"{name} | t={index / fps:4.1f}s | detections: {len(boxes)} | conf>={conf:.2f}",
                            (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                writer.write(small)
                written += 1
            index += 1
        capture.release()
        writer.release()
        print(f"{name}: wrote {written} frames to {OUT / f'demo_{name}.mp4'}")

        for frame_id in cfg["panels"]:
            image = cv2.imread(f"{cfg['frames']}/{frame_id}.jpg")
            if image is None:
                continue
            h, w = image.shape[:2]
            left, right = image.copy(), image.copy()
            gt = read_gt(Path(cfg["gt"]) / f"{frame_id}.txt", w, h)
            pred = predict(model, image, conf, imgsz)
            draw(left, gt, (0, 255, 0), 6)
            draw(right, pred, (0, 0, 255), 6)
            panel = cv2.hconcat([left, right])
            s = 1600 / panel.shape[1]
            panel = cv2.resize(panel, (1600, int(panel.shape[0] * s)), interpolation=cv2.INTER_AREA)
            cv2.putText(panel, f"Ground truth: {len(gt)}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(panel, f"Compact detector: {len(pred)}", (812, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imwrite(str(OUT / f"{frame_id}.jpg"), panel, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if frame_id in CROPS:  # short strip of the panel for the README
                top, bottom = CROPS[frame_id]
                cv2.imwrite(str(OUT / f"{frame_id}_crop.jpg"), panel[top:bottom], [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{name}: wrote comparison panels")


if __name__ == "__main__":
    main()
