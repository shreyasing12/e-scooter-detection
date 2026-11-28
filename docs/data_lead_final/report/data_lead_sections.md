# Detecting Parked and Fallen E-Scooters on Campus with a Fine-Tuned YOLO Detector

## Introduction

Electric scooters are a convenient form of short-distance transportation on university campuses. However, improperly parked or fallen scooters can obstruct pedestrian pathways and create accessibility and safety concerns. An automated computer vision system that detects scooters and distinguishes their orientation can support more efficient monitoring of these conditions.

This project investigates an object detection approach based on a fine-tuned YOLO detector. The detection task consists of two classes: upright scooters and fallen scooters. The study examines detection accuracy, the effect of training dataset size, and common failure cases. Campus deployment is the intended application, while the experiments reported here use externally sourced scooter imagery.

## Dataset Collection and Preparation

The experimental dataset was constructed using two externally sourced Roboflow scooter datasets. The original project plan proposed collecting campus photographs, but the experimental dataset instead used online imagery supplied through two team members.

The Data Lead organized the received images, reviewed their annotations, standardized the class definitions, screened duplicate and potentially related images, and prepared the experimental dataset.

The final experimental package was designated provisional_v1, Revision 2. It contains 1,107 images and 1,183 annotated scooter instances.

The dataset was retained in provisional status because complete source permissions, geographic provenance, and independent annotation verification had not been confirmed.

## Annotation Methodology

Annotations follow the YOLO object detection format, in which each object is represented by a class identifier and normalized bounding-box coordinates.

The class mapping is:

- Class 0: scooter_upright
- Class 1: scooter_fallen

Upright scooters are scooters standing in their normal vertical orientation. Fallen scooters are scooters lying on their side or clearly resting in a fallen orientation.

The annotation guidelines specify one bounding box per visible scooter, including the visible handlebars, deck, and wheels where appropriate. Multiple scooters should be annotated individually. Bicycles, motorcycles, strollers, and toy scooters are excluded from the target classes.

Manual review was performed to identify incorrect class assignments, unsuitable images, and bounding-box problems. Technical validation checked image-label correspondence, class identifiers, normalized coordinate bounds, duplicate annotations, and file integrity.

Technical validation does not guarantee that every annotation is semantically correct. The subsequent failure analysis identified remaining potential annotation inconsistencies.

A subsequent annotation reconciliation audit compared all 1,107 frozen annotation files with their recorded manual review decisions. All records matched within the numerical comparison tolerance, with zero mismatches. This establishes consistency with the recorded review decisions, rather than independent semantic annotation correctness. Nine potential validation annotation concerns were documented for future investigation without changing the frozen dataset.

## Dataset Partitioning

The dataset was divided into training, validation, and reserved test partitions using approximately 70%, 15%, and 15% of the images, respectively.

Potentially related images were grouped during partition preparation, and duplicate screening was performed to reduce leakage risk. Geographic separation could not be independently established because reliable capture-location metadata was unavailable.

| Partition | Images | Upright boxes | Fallen boxes | Total boxes |
|---|---:|---:|---:|---:|
| Training | 775 | 797 | 28 | 825 |
| Validation | 166 | 168 | 6 | 174 |
| Reserved test | 166 | 178 | 6 | 184 |
| Total | 1107 | 1143 | 40 | 1183 |

Fallen scooters account for approximately 3.38% of the annotated instances. This substantial class imbalance is an important limitation when interpreting class-specific detection performance.

The validation partition remained fixed throughout the data-fraction experiments. The reserved test partition was not evaluated by the Data Lead.

![Distribution of images across the training, validation, and reserved test partitions.](figures/data_lead/01_dataset_partitions.png)

*Distribution of images across the training, validation, and reserved test partitions.*

![Overall distribution of upright and fallen scooter annotations in the frozen dataset.](figures/data_lead/02_class_distribution.png)

*Overall distribution of upright and fallen scooter annotations in the frozen dataset.*

## Data-Fraction Ablation

Three experiments were conducted to investigate the effect of training dataset size on detection performance.

Nested subsets representing approximately 25%, 50%, and 100% of the training partition were constructed using a fixed random seed of 42. The subsets contained 194, 388, and 775 images, respectively.

| Training fraction | Images | Upright boxes | Fallen boxes |
|---|---:|---:|---:|
| 25% | 194 | 200 | 7 |
| 50% | 388 | 395 | 14 |
| 100% | 775 | 797 | 28 |

All three experiments used the same pretrained YOLO26n initialization, 640-pixel input size, batch size of 16, AdamW optimizer, random seed of 42, and 100 training epochs. Training was performed using a Tesla T4 GPU in Google Colab.

The best checkpoint from each experiment was evaluated on the same 166-image validation partition using the native Ultralytics validation procedure.

The experimental notebook was organized to preserve the successful training code, historical outputs, and execution records. Static source checks, notebook schema validation, and checksum verification were completed. An independent end-to-end rerun has not been performed. The original training artifacts remain unchanged.

## Ablation Results

| Training fraction | mAP50 (%) | mAP50-95 (%) | Precision (%) | Recall (%) | Upright AP (%) | Fallen AP (%) |
|---|---:|---:|---:|---:|---:|---:|
| 25% | 53.80 | 35.58 | 69.98 | 49.28 | 62.91 | 8.25 |
| 50% | 56.67 | 44.31 | 89.14 | 52.58 | 73.78 | 14.85 |
| 100% | 56.93 | 48.11 | 70.71 | 53.61 | 79.72 | 16.50 |

Class-specific AP values are averaged over IoU thresholds from 0.50 to 0.95.

Increasing the training fraction from 25% to 100% improved mAP50 by 3.13 percentage points and mAP50-95 by 12.53 percentage points.

Upright scooter AP increased from 62.91% to 79.72%, while fallen scooter AP increased from 8.25% to 16.50%.

The 100% training fraction achieved the highest mAP50, mAP50-95, recall, and class-specific AP among the three experiments. The 50% experiment achieved the highest reported precision.

Training durations were approximately 8.24, 13.28, and 22.99 minutes for the 25%, 50%, and 100% experiments, respectively.

These results indicate that increasing the available training data improved overall detection performance in this experimental series. However, the low fallen-scooter AP indicates that the minority class remains difficult to detect reliably.

The experiments used one random seed and an equal number of epochs rather than an equal number of optimizer updates. Consequently, the results should not be interpreted as isolating dataset size from every other training-budget effect.

The native Ultralytics metrics should be distinguished from results produced by the team's separate shared evaluation procedure.

![Validation detection performance for the 25, 50, and 100 percent training-data subsets.](figures/data_lead/01_data_fraction_performance.png)

*Validation detection performance for the 25, 50, and 100 percent training-data subsets.*

![Per-class AP across IoU thresholds from 0.50 to 0.95 for the three training-data fractions.](figures/data_lead/02_per_class_performance.png)

*Per-class AP across IoU thresholds from 0.50 to 0.95 for the three training-data fractions.*

## Failure Analysis

The best checkpoint from the 100% data-fraction experiment was used to generate predictions for all 166 validation images at a confidence threshold of 0.25 and a inference IoU parameter of 0.70.

A staged, greedy, one-to-one bounding-box matching procedure was applied. Correct-class predictions with IoU of at least 0.50 were matched first. Remaining overlapping predictions were examined for orientation errors and insufficient localization overlap.

| Diagnostic outcome | Count |
|---|---:|
| Correct detections | 163 |
| Orientation errors | 3 |
| Localization errors | 2 |
| Unmatched false positives | 21 |
| Unmatched false negatives | 6 |

For fixed-threshold diagnostic calculations, orientation and localization errors contribute to both false-positive and false-negative totals. This produces 26 effective false positives and 11 effective false negatives.

The resulting diagnostic precision, recall, and F1 score were 86.24%, 93.68%, and 89.81%, respectively. These values are specific to the diagnostic matching procedure and are not replacements for the official validation AP metrics.

A total of 26 validation images contained at least one detected error, while 140 contained no error under this procedure.

The visual review records assign one primary category to each of the 26 error-containing images.

| Primary visual category | Images |
|---|---:|
| Occlusion | 5 |
| Nighttime | 2 |
| Partial visibility | 5 |
| Other | 14 |
| Total | 26 |

The other category includes potential annotation inconsistencies, duplicate detections, and background confusion. These visual categories describe observed conditions and should not be treated as experimentally established causes.

Potential annotation inconsistencies were documented without changing the frozen evaluation labels. This preserves the comparability of the completed experiments.

The object-level diagnostic analysis used a confidence threshold of 0.25, a matching IoU threshold of 0.50, and a localization-error IoU threshold of 0.10. These fixed-threshold diagnostic measurements are distinct from the native validation precision and recall reported for the ablation experiments.

## Additional Dataset Screening

An additional collection of 214 images was received to address the limited representation of fallen scooters.

The collection underwent technical validation, duplicate screening, and preliminary visual screening. One duplicate was rejected, 47 images were held because of apparent composite-image concerns, and six images were held because of source-rights concerns.

The remaining 160 images consisted of 62 targeted-review images and 98 provisional candidates.

Full-resolution annotation verification, corrections, source verification, and approval for integration were not completed. Therefore, the additional collection was not merged into Revision 2 and was not used in the reported experiments.

## Limitations and Future Work

The primary limitation is the severe class imbalance, with only 40 fallen-scooter annotations across the complete dataset and six in the validation partition.

The dataset contains externally sourced imagery rather than a verified campus-specific collection. Geographic separation, lighting distribution, source permissions, and complete independent annotation verification remain unresolved.

The absence of dedicated negative images limits the assessment of false detections in scooter-free environments.

Future work should include collecting representative campus imagery, increasing the number of verified fallen-scooter examples, adding hard-negative images, independently reviewing annotations, and repeating experiments across multiple random seeds.

The reported ablation results are validation results. Final reserved-test evaluation and hardware-specific inference-speed measurements are separate team deliverables and are not claimed here.

A dataset-wide lighting review queue was prepared for all 1,107 images, but the lighting classifications were not independently confirmed. Therefore, dataset-wide lighting percentages are not reported. The dataset remains provisional because source permissions, course authorization, independent annotation verification, and geographic separation have not been confirmed.

## Individual Contribution: Data Lead

Roshini was responsible for organizing the received datasets, manually reviewing and standardizing annotations, screening duplicate and related images, preparing the provisional dataset partitions, creating reproducible training subsets, and developing dataset validation and integrity-checking workflows.

The Data Lead also completed the three data-fraction training experiments, prepared experiment tables and figures, generated validation predictions, performed quantitative failure matching, prepared visual failure review evidence, and screened the additional 214-image collection.

The original experimental dataset and completed model artifacts were preserved throughout the additional dataset screening process.

## Source References

1. Roboflow Universe, Scooters dataset, version 1:
   https://universe.roboflow.com/dataset-elrwz/scooters-5yqtk/dataset/1

2. Roboflow Universe, Scooter dataset, version 1:
   https://universe.roboflow.com/1-rtt72/scooter-etuqi/dataset/1

3. Ultralytics YOLO documentation:
   https://docs.ultralytics.com/

Source references identify the datasets used but do not establish permission for redistribution or instructor approval of the revised collection method.
