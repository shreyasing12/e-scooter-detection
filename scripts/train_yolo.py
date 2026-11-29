"""Train YOLO26 models for the model-size ablation (n / s / m).
 
Usage:
    python scripts/train_yolo.py --model yolo26s.pt --name yolo26s_640_d25
"""
import argparse
from ultralytics import YOLO
 
 
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolo26n.pt")
    p.add_argument("--name", required=True)
    p.add_argument("--data", default="/content/drive/MyDrive/twisha_cs4391/provisional_dataset_v1/data_25.yaml")
    p.add_argument("--project", default="runs")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
 
    model = YOLO(a.model)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                seed=a.seed, project=a.project, name=a.name)
 
 
if __name__ == "__main__":
    main()
