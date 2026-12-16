from pathlib import Path
import argparse
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "ultralytics/cfg/models/11/yolo11.yaml"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error("Dataset YAML does not exist")
    model = YOLO(str(MODEL), task="detect")
    model.train(data=str(args.data.resolve()), device=args.device, epochs=args.epochs,
                batch=args.batch, imgsz=args.imgsz, single_cls=True, pretrained=False,
                cache=False, close_mosaic=0, workers=0, optimizer="SGD", amp=False,
                patience=50, iou=0.5, project=str(ROOT / "runs/train"), name="exp")
