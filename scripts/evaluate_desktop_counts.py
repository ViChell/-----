import csv
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "evaluation"
WEIGHTS = ROOT / "weights" / "desktop_yolo11s_3e.pt"
CONFIDENCE = 0.25


def main():
    with (EVAL / "count_baseline.csv").open(encoding="utf-8-sig", newline="") as f:
        frames = list(csv.DictReader(f))

    if len(frames) != 6:
        raise ValueError(f"Expected 6 reviewed frames, found {len(frames)}")

    model = YOLO(WEIGHTS)
    rows = []

    for frame in frames:
        frame_id = frame["frame_id"]
        image = EVAL / "frames_1fps" / f"{frame_id}.jpg"
        result = model.predict(
            source=str(image), imgsz=640, conf=CONFIDENCE,
            device="cpu", verbose=False
        )[0]

        actual = int(frame["actual"])
        predicted = len(result.boxes)
        rows.append({
            "frame_id": frame_id,
            "actual": actual,
            "constant_prediction": int(frame["predicted"]),
            "model_prediction": predicted,
            "model_absolute_error": abs(predicted - actual),
        })

    output = EVAL / "desktop_counts.csv"
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    for row in rows:
        print(f"{row['frame_id']}: actual={row['actual']}, "
              f"model={row['model_prediction']}, "
              f"error={row['model_absolute_error']}")

    mae = sum(row["model_absolute_error"] for row in rows) / len(rows)
    print(f"Desktop YOLO11s count MAE: {mae:.2f} vehicles/frame")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()