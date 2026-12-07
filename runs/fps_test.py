import glob, numpy as np
from ultralytics import YOLO
model = YOLO("best.pt")
imgs = sorted(glob.glob("test_images/*.jpg"))
for p in imgs[:10]:                       # warm-up, not counted
    model.predict(p, imgsz=640, device="cpu", verbose=False)
t = []
for p in imgs:
    s = model.predict(p, imgsz=640, device="cpu", verbose=False)[0].speed
    t.append(s["preprocess"] + s["inference"] + s["postprocess"])
print(f"mean {np.mean(t):.1f} ms | median {np.median(t):.1f} ms | {1000/np.mean(t):.1f} FPS")