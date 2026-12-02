"""Train the compact (<500k parameter) vehicle detector from scratch.

Settings that differ from the YOLO11s baseline, and why:
- model: models/yolo11-vehicle-437k.yaml (437,707 parameters). No pretrained
  weights exist for this width, so it starts from random initialisation.
- nbs equals batch: with the default nbs=64 and batch=2, Ultralytics accumulated
  gradients over 32 batches, so the 3-epoch baseline received only 2 optimizer
  steps. Here every batch is one optimizer step.
- imgsz=1280: source frames are 3840x2160, so 640 shrinks vehicles six-fold and a
  car at 200-400 m becomes 5-10 px. 1280 keeps it at roughly 10-20 px.
- save_period=10 keeps periodic checkpoints so the final choice can be made on the
  validation clip (A) after training. The held-out clip is never used here.
"""
import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", default="yolo11_vehicle_437k_1280")
    parser.add_argument("--resume", help="Path to last.pt of an interrupted run; continues it with its saved settings")
    args = parser.parse_args()

    if args.resume:
        YOLO(args.resume).train(resume=True)
        return

    model = YOLO("models/yolo11-vehicle-437k.yaml")
    model.train(
        data="dataset.yaml",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        nbs=args.batch,
        patience=50,
        cache="disk",
        workers=args.workers,
        device=args.device,
        seed=0,
        deterministic=True,
        save_period=10,
        plots=False,
        project="runs/compact",
        name=args.name,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
