# Data Fraction Ablation Results

Dataset: provisional_v1, package revision 2.

Model: YOLO26n initialized from pretrained weights.

Training fractions: 25%, 50%, and 100%.

All experiments used 100 epochs, image size 640,
batch size 16, seed 42, and AdamW.

The validation partition contained 166 images
and remained fixed across experiments.

Reported summary metrics are from best-checkpoint
Ultralytics validation. Learning curves show
per-epoch validation metrics.

CSV ablation_results.csv stores metrics as fractions.
CSV ablation_report_table_percent.csv stores
performance metrics as percentages.

The reserved test partition was not evaluated.

The 100% experiment achieved the highest overall
validation mAP and recall. The 50% experiment
achieved the highest precision.

Fallen scooter detection remains substantially
weaker than upright scooter detection.

Limitations include class imbalance, few fallen
validation examples, externally sourced images,
unverified geographic separation, a single random
seed, and different numbers of optimizer updates
under equal-epoch training.

Independent reproduction and source permissions
remain pending.

FPS is not reported because it was not measured
in these experiments.

Additional scooter images were not included in
these experiments.
