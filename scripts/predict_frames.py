"""Run a detector on a folder of frames; save YOLO .txt predictions with confidence.

Example:
  python scripts/predict_frames.py --weights weights/compact_yolo11_437k.pt \
      --images evaluation/frames_1fps --out evaluation/predictions/compact/pexels_32179597
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--max-det", type=int, default=300)
    args = parser.parse_args()

    model = YOLO(args.weights)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(args.images).glob("*.jpg")):
        result = model.predict(str(path), imgsz=args.imgsz, conf=args.conf, max_det=args.max_det,
                               device="cpu", verbose=False)[0]
        lines = [
            f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f} {c:.4f}"
            for (x, y, w, h), c in zip(result.boxes.xywhn.tolist(), result.boxes.conf.tolist())
        ]
        (out / f"{path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print(f"Saved predictions for {len(list(out.glob('*.txt')))} frames to {out}")


if __name__ == "__main__":
    main()
