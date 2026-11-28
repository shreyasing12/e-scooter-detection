"""
Speed benchmark for YOLO and Faster R-CNN.

Timing boundary: preprocessed tensor in -> final detections out
(includes NMS/postprocessing for BOTH model types, so the comparison is fair).
Image loading and resizing are NOT timed.
"""
import argparse, glob, os, platform, time
import numpy as np
import pandas as pd
import torch
from PIL import Image


def get_device_name(device):
    if device == "cuda":
        return torch.cuda.get_device_name(0)
    return platform.processor() or platform.machine()


def load_batches(folder, imgsz, batch, device, n_batches=20):
    """Load real images, resize to imgsz x imgsz, group into batches on the device."""
    paths = []
    for ext in ("jpg", "jpeg", "png"):
        paths += glob.glob(os.path.join(folder, "**", f"*.{ext}"), recursive=True)
    paths = sorted(paths)
    if not paths:
        raise SystemExit(f"No images found in {folder}")
    needed = n_batches * batch
    paths = (paths * (needed // len(paths) + 1))[:needed]

    tensors = []
    for p in paths:
        img = Image.open(p).convert("RGB").resize((imgsz, imgsz))
        t = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
        tensors.append(t)
    batches = [torch.stack(tensors[i:i + batch]).to(device)
               for i in range(0, len(tensors), batch)]
    return batches


def build_yolo(weights, device, imgsz, conf):
    from ultralytics import YOLO
    model = YOLO(weights)
    dev = 0 if device == "cuda" else "cpu"

    def run(x):
        return model.predict(x, imgsz=imgsz, conf=conf, device=dev,
                            verbose=False)
    return run


def build_frcnn(weights, device, imgsz):
    import sys
    sys.path.insert(0, os.getcwd())      # lets Python find the baselines folder
    from baselines.faster_rcnn import build_model

    model = build_model(pretrained=False)   # teammate's exact setup, no download
    state = torch.load(weights, map_location="cpu")
    model.load_state_dict(state)
    model.to(device).eval()
    print("Faster R-CNN loaded with teammate's build_model()")

    def run(x):
        with torch.no_grad():
            return model(list(x))   # torchvision wants a LIST of image tensors
    return run

def benchmark(run, batches, warmup, runs, device):
    for i in range(warmup):                       # warm-up, not timed
        run(batches[i % len(batches)])
    if device == "cuda":
        torch.cuda.synchronize()

    times = []
    for i in range(runs):
        x = batches[i % len(batches)]
        if device == "cuda":
            torch.cuda.synchronize()              # GPU is asynchronous: wait first
        t0 = time.perf_counter()
        run(x)
        if device == "cuda":
            torch.cuda.synchronize()              # wait for the GPU to finish
        times.append((time.perf_counter() - t0) * 1000)
    return np.array(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["yolo", "frcnn"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--label", required=True, help="name shown in results, e.g. yolo26n_pretrained")
    ap.add_argument("--images", required=True, help="folder of validation images")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--machine", default="", help="e.g. Colab-T4 or Laptop")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--out", default="runs/eval/benchmark_results.csv")
    a = ap.parse_args()

    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} ({get_device_name(device)})")

    batches = load_batches(a.images, a.imgsz, a.batch, device)
    run = (build_yolo(a.weights, device, a.imgsz, a.conf) if a.model == "yolo"
           else build_frcnn(a.weights, device, a.imgsz))

    t = benchmark(run, batches, a.warmup, a.runs, device)
    per_img = t / a.batch
    row = {
        "model": a.label, "machine": a.machine, "device": device,
        "device_name": get_device_name(device), "imgsz": a.imgsz,
        "batch": a.batch, "warmup": a.warmup, "runs": a.runs,
        "mean_ms_per_img": round(per_img.mean(), 2),
        "median_ms_per_img": round(np.median(per_img), 2),
        "p95_ms_per_img": round(np.percentile(per_img, 95), 2),
        "fps": round(1000 / per_img.mean(), 2),
        "torch": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
    }
    print(row)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df = pd.DataFrame([row])
    df.to_csv(a.out, mode="a", header=not os.path.exists(a.out), index=False)
    print(f"Saved to {a.out}")


if __name__ == "__main__":
    main()