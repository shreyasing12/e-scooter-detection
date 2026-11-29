# Benchmark Settings

## Models
- Pretrained YOLO: yolo26n.pt
- Faster R-CNN: ResNet50 FPN, built with build_model(pretrained=False) from baselines/faster_rcnn.py, weights best.pth (3 classes)
- Fine-tuned YOLO: <add when Twisha's weights arrive>

## Common settings
- Input size: 640 (both models)
- Batch size: 1
- Precision: FP32
- Confidence threshold: 0.001 (matches Faster R-CNN's box_score_thresh)
- Timing boundary: preprocessed tensor in -> final detections out (includes NMS). Image loading is not timed.
- Images: real validation images from data/provisional_dataset_v1/valid/images, cycled
- GPU timing uses torch.cuda.synchronize() before and after each run

## Run counts
- YOLO: 20 warm-up, 100 timed
- Faster R-CNN (laptop CPU): 5 warm-up, 30 timed
- Faster R-CNN (Colab GPU): 20 warm-up, 100 timed

## Hardware
- Laptop: Intel(R) Core(TM) 7 150U, 10 core count, 16GB RAM, Windows, plugged in, Best performance mode
- Colab: <GPU name from nvidia-smi>
- PyTorch: 2.15.0 (+cpu on laptop)














# Benchmark Settings

Speed benchmarks (latency and FPS) for the scooter detection baselines.
Script: `evaluation/benchmark_speed.py`

## Models benchmarked
| Label | Model | Weights |
|---|---|---|
| yolo26n_pretrained | Pretrained YOLO26n (no fine-tuning) | yolo26n.pt |
| faster_rcnn | Faster R-CNN ResNet50 FPN, 3 classes (background, upright, fallen) | weights/best.pth |
| yolo_finetuned | Fine-tuned YOLO | PENDING (waiting for Twisha's weights) |

Faster R-CNN is built with `build_model(pretrained=False)` from `baselines/faster_rcnn.py`.
That function sets min_size=640, max_size=640, box_score_thresh=0.001 and
box_detections_per_img=100.

## Common settings (same for every model and machine)
- Input size: 640x640 (images resized to 640)
- Batch size: 1
- Precision: FP32
- Confidence threshold: 0.001 (YOLO conf=0.001 matches Faster R-CNN box_score_thresh=0.001)
- Mode: inference only (model.eval() and torch.no_grad() for Faster R-CNN)
- Images: real validation images from data/provisional_dataset_v1/valid/images, cycled in order
- Timing boundary: preprocessed tensor in -> final detections out, including NMS/postprocessing.
  Image loading and resizing are NOT timed.
- Timer: time.perf_counter(), in milliseconds per image
- GPU runs call torch.cuda.synchronize() before and after every timed run
- Metrics reported: mean, median, p95 latency (ms/image) and FPS (1000 / mean latency)

## Run counts
| Model | Machine | Warm-up runs | Timed runs |
|---|---|---|---|
| YOLO26n pretrained | Laptop CPU | 20 | 100 |
| Faster R-CNN | Laptop CPU | 5 | 30 |
| YOLO26n pretrained | Colab T4 GPU | 20 | 100 |
| Faster R-CNN | Colab T4 GPU | 20 | 100 |

Faster R-CNN used fewer runs on the laptop CPU because each pass takes about 2 seconds.

## Hardware and software
**Laptop (CPU only)**
- CPU: Intel(R) Core(TM) 7 150U
- Cores / logical processors: 10 / 12
- RAM: 16 GB
- OS: Windows
- Conditions: plugged in, Best performance power mode, other apps closed
- PyTorch: 2.15.0+cpu
- Torch CPU threads: 8 (YOLO) and 10 (Faster R-CNN), as set by each library at runtime

**Colab (GPU)**
- GPU: Tesla T4
- PyTorch: 2.14.1+cu130

## Results summary
| Model | Machine | Mean ms/img | Median ms/img | p95 ms/img | FPS |
|---|---|---|---|---|---|
| YOLO26n pretrained | Laptop CPU | 75.71 | 74.12 | 84.57 | 13.21 |
| Faster R-CNN | Laptop CPU | 1837.68 | 1859.96 | 2052.87 | 0.54 |
| YOLO26n pretrained | Colab T4 | 10.83 | 10.56 | 12.53 | 92.30 |
| Faster R-CNN | Colab T4 | 54.59 | 54.38 | 57.20 | 18.32 |

Full data: `benchmark_results.csv` (merged from `benchmark_laptop.csv` and `benchmark_colab.csv`).

## Notes and caveats
- Laptop and Colab numbers are separate comparisons. Do not compare them directly.
- The Colab T4 is a shared GPU, so small run-to-run variation is expected.
- The fine-tuned YOLO rows will be added when the weights are available.
- Pending confirmation from the Data Lead: the YOLO evaluator also used conf=0.001.