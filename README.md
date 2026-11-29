# e-scooter-detection
CS 4391 Computer Vision - E-Scooter Detection using YOLO and Faster R-CNN
 
---
 
## Model-Size Ablation (YOLO26n vs YOLO26s)
 
Experiments by Twisha. Both models were trained with identical settings: 100 epochs, 640 px, batch 16, seed 42, on the `data_25.yaml` dataset config.
 
### Results
 
| Run | Params (M) | Best epoch | Precision | Recall | mAP50 | mAP50-95 |
|:--|--:|--:|--:|--:|--:|--:|
| yolo26n_640_d25 | 2.53 | 98 | 0.597 | 0.500 | 0.559 | 0.387 |
| yolo26s_640_d25 | 9.95 | 98 | 0.854 | 0.495 | 0.544 | 0.340 |
 
Full table: `report/ablation_table.md`. Per-run metrics and graphs: `results/<run>/` (`results.csv`, `args.yaml`, `results.png`, confusion matrices, PR curves). Figures for the report: `report/figures/`.
 
### Trained weights
 
Google Drive (`best.pt` for each run): https://drive.google.com/drive/folders/1FeoT2LhyUTKbdS62qZm9JLWKTCDE6foh?usp=drive_link
 
Weights are not stored in this repo (the `.pt` files are gitignored).
 
### Reproduction
 
1. Install dependencies: `pip install ultralytics pyyaml`
2. Build the dataset config with `scripts/setup_dataset.py`, which produces `data_25.yaml`.
3. Train each model size:
 
```bash
python scripts/train_yolo.py --model yolo26n.pt --name yolo26n_640_d25
python scripts/train_yolo.py --model yolo26s.pt --name yolo26s_640_d25
```
 
4. Use `--data /path/to/data_25.yaml` if your dataset is not at the default Drive path. Training used a Tesla T4 GPU on Google Colab.
5. Compare runs by reading each run's `results.csv` (best epoch by mAP50-95).
 
The Colab notebook used for these runs is in `notebooks/`.
runs - Google Drive
drive.google.com
