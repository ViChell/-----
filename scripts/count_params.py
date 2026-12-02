import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="Path to a YOLO .pt or .yaml file")
    args = parser.parse_args()

    model = YOLO(args.model).model
    total = sum(parameter.numel() for parameter in model.parameters())

    print(f"Model: {args.model}")
    print(f"Parameters: {total:,}")
    print(f"Limit: < 500,000")
    print("Result: PASS" if total < 500_000 else "Result: FAIL")


if __name__ == "__main__":
    main()