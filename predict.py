import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=2)
    args = vars(parser.parse_args())
    from ultralytics import YOLO
    model = YOLO(args.pop("weights"))
    if model.task != "detect":
        parser.error("Detection weights required")
    model.predict(**args, project=str(ROOT / "runs"), name="predict", save=True)
