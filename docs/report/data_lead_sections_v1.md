# Detecting Parked and Fallen E-Scooters on Campus

## Introduction, Dataset and Annotation Methodology

Dataset version: provisional v1, package revision 2

### 1. Introduction

Electric scooters have become a convenient mode of
short-distance transportation, particularly in university
environments. However, fallen or improperly positioned
scooters can obstruct sidewalks, ramps and pedestrian
pathways, creating accessibility and safety concerns.

Automated scooter detection provides a potential approach
for identifying these objects in images and video and
distinguishing their physical orientation.

This project investigates an application-oriented computer
vision approach based on fine-tuning a pretrained YOLO
object detector. The detection task consists of two classes:
upright electric scooters and fallen electric scooters.

The objective is to evaluate whether a lightweight object
detector can distinguish these orientations while maintaining
practical inference speed.

The planned evaluation considers mean average precision,
per-class detection performance, precision, recall, F1 score
and inference speed. Comparisons with baseline detectors and
controlled ablation experiments are intended to characterize
the accuracy and computational trade-offs.

The current dataset preparation stage establishes the
input data and experimental partitions. Model performance
must be established separately through training and evaluation.

### 2. Dataset

#### 2.1 Dataset Acquisition

The original project proposal specified approximately
1000 independently collected campus photographs.

During project execution, the team adopted an alternative
workflow using externally sourced electric scooter images.

The resulting provisional dataset contains 1107 curated
images obtained from two Roboflow dataset sources.

| Dataset source | Publisher | Selected images |
|---|---|---:|
| scooter, version 1 | capstone1 | 931 |
| Scooters, version 1 | Dataset | 176 |
| Total | | 1107 |

The first source originally provided generic object
annotations rather than the two orientation classes
required by this project.

The Data Lead reviewed the selected annotations, assigned
project-specific orientation classes and corrected bounding
boxes where necessary.

The second source provided existing orientation annotations,
which were reviewed during curation and dataset preparation.

The source export for the first dataset declares a
Creative Commons Attribution 4.0 license. Publisher-level
license and augmentation details for the second source
remain independently unconfirmed.

The second source contributor reported auto-orientation,
640 x 640 resizing and no additional augmentation.

The original dataset creators retain attribution for
their source material. The project-specific annotation
review and dataset preparation are distinct contributions.

Because the images were externally sourced, the dataset
cannot be described as an independently collected campus
photography dataset.

Course approval for this alternative acquisition method
and underlying image usage rights remain unconfirmed.

#### 2.2 Image Curation

The imported datasets underwent technical inspection,
candidate screening and manual annotation review.

Images were assessed for identifiable electric scooters,
orientation clarity, annotation suitability and potential
duplication.

Non-target objects and ambiguous examples were excluded
or deferred rather than assigned uncertain class labels.

The recorded candidate-image review decisions were:

| Review outcome | Images |
|---|---:|
| Initially approved | 1109 |
| Rejected | 15 |
| Deferred | 65 |
| Total recorded decisions | 1189 |

Two initially approved images were subsequently withheld
because of unresolved object or orientation ambiguity.

This produced a final provisional inventory of 1107 images.

The review-decision counts describe the recorded annotation
review workflow rather than the complete number of images
available from the original external publishers.

#### 2.3 Dataset Partitioning

The curated dataset was partitioned into approximately
70% training, 15% validation and 15% testing data.

The split procedure considered known related-image groups,
original source partition information and representation
of the minority fallen-scooter class.

Original training and testing assignments from the first
source were preserved for the selected images belonging
to those partitions.

Known related images were kept together to reduce the
risk of information leakage.

The preparation pipeline also screened for exact duplicate
images and potential near-duplicates using image hashes
and perceptual difference hashes.

No exact image hash or known related-image group was
detected across the resulting partitions.

Geographic location identifiers were unavailable or
incomplete. Therefore, the resulting partitions must not
be described as a verified location-based split.

Validation data are reserved for model selection.
The test partition is fixed in the dataset package and
should remain excluded from model selection and tuning.

#### 2.4 Dataset Statistics

| Partition | Images | Upright boxes | Fallen boxes | Total boxes |
|---|---:|---:|---:|---:|
| Training | 775 | 797 | 28 | 825 |
| Validation | 166 | 168 | 6 | 174 |
| Testing | 166 | 178 | 6 | 184 |
| Total | 1107 | 1143 | 40 | 1183 |

The dataset contains 1183 object annotations across
1107 images. Some images contain multiple scooters,
each represented by a separate bounding box.

Upright scooters account for approximately 96.62% of
annotations, while fallen scooters account for 3.38%.

The fallen class is represented in every partition.

| Partition | Fallen-positive images |
|---|---:|
| Training | 26 |
| Validation | 4 |
| Testing | 6 |
| Total | 36 |

The substantial class imbalance may influence detector
learning and minority-class evaluation reliability.

Consequently, aggregate detection metrics should be
interpreted alongside per-class precision, recall and
average precision.

No verified negative-only images are included in the
current dataset. Reliable lighting-category statistics
are also unavailable.

### 3. Annotation and Quality Control

#### 3.1 Annotation Protocol

The project defines two object detection classes:

- Class 0: scooter_upright
- Class 1: scooter_fallen

An upright scooter is supported by its wheels or
kickstand, remains upright while leaning against a
support, or is being ridden with its wheels on the ground.

A fallen scooter is lying on its side or has tipped
over such that its body or handlebar rests on the ground.

Each identifiable electric scooter receives one tight
bounding box enclosing its visible components, including
the deck, wheels and handlebars where visible.

Images containing multiple scooters receive a separate
annotation for each identifiable scooter.

Bicycles, motorcycles, strollers and non-electric toy
scooters are not target objects.

Ambiguous and heavily occluded scooters are flagged for
review rather than assigned an uncertain orientation.

Annotations follow the YOLO detection format:

    class_id x_center y_center width height

The bounding-box coordinates are normalized relative
to the image dimensions.

#### 3.2 Annotation Verification

Existing source annotations were inspected for class
consistency, orientation and bounding-box suitability.

Generic scooter annotations were converted into the
project-specific upright and fallen classes.

Incorrect or unsuitable annotations were corrected
where necessary, while unresolved cases were excluded
from the provisional dataset.

This manual review is distinct from the independent
annotation cross-check specified in the project plan.

The planned independent review of approximately 10%
of labeled images remains pending. No inter-annotator
agreement rate or independent annotation accuracy
measurement is currently available.

#### 3.3 Technical Dataset Validation

The exported dataset underwent technical validation
covering:

- Image readability.
- Image and label file correspondence.
- Valid class identifiers.
- Finite and normalized bounding-box coordinates.
- Bounding-box geometry.
- Manifest consistency.
- Exact image hash separation between partitions.
- Known related-image group separation.
- Dataset and annotation counts.

The technical validation reported zero errors across
1107 images and their corresponding annotation files.

The YOLO dataset loading pipeline was additionally
tested using Ultralytics 8.4.215 and PyTorch 2.2.2
on CPU at an input image size of 640.

All three training subsets and both evaluation
partitions passed the dataset loading checks.

The repository setup, validation and subset preparation
scripts were executed on a temporary dataset extraction.

All training subset manifests and statistics were
reproduced exactly, and all 2214 image and label files
remained byte-identical.

These checks establish technical consistency and
reproducibility of the prepared dataset. They do not
establish semantic annotation accuracy, geographic
independence or detector performance.

### 4. Data-Fraction Ablation Methodology

To investigate the relationship between training-data
quantity and detection performance, three nested training
subsets were prepared.

| Training fraction | Images | Upright boxes | Fallen boxes |
|---|---:|---:|---:|
| 25% | 194 | 200 | 7 |
| 50% | 388 | 395 | 14 |
| 100% | 775 | 797 | 28 |

The actual training fractions are approximately 25.03%,
50.06% and 100%.

Subset selection uses random seed 42 and accounts for
known related-image groups and fallen-class representation.

The 25% subset is contained within the 50% subset,
which is contained within the complete training set.

All experiments retain the same 166 validation images
and the same 166 test images.

The intended experimental protocol holds model
architecture, pretrained initialization, image size,
epochs, optimizer, augmentation settings and training
seed constant while varying the training-data fraction.

The final settings must be coordinated with the model
training workflow.

Using equal epoch counts with different dataset sizes
may result in different numbers of optimization steps.
This should be considered when interpreting the
data-fraction experiment.

The validation results should include mAP50,
mAP50-95 and per-class performance.

The subsets have been prepared and technically verified.
Actual model training, recorded run results and
performance comparisons remain pending.

### 5. Dataset Limitations

The current dataset has several limitations.

First, the externally sourced images do not establish
verified campus-specific geographic coverage.

Second, the fallen-scooter class is substantially
underrepresented. Only six fallen annotations appear
in the test partition, limiting the reliability of
minority-class performance estimates.

Third, the absence of verified negative-only images
limits assessment of false detections on scooter-free
scenes.

Fourth, lighting and geographic metadata are incomplete,
preventing reliable stratified analysis by these factors.

Fifth, exact and perceptual hash screening cannot
guarantee that every visually related scene has been
identified.

Independent annotation cross-checking and privacy
screening have not been established.

Finally, course approval and underlying source usage
rights remain unconfirmed.

These limitations should be considered when interpreting
future experimental results and any claims regarding
generalization to campus environments.

### 6. Dataset Reproducibility

The dataset package includes image and label partitions,
class configurations, training subset manifests,
aggregate statistics and technical verification records.

The packaged setup script regenerates machine-specific
dataset paths after extraction.

Package revision 2 preserves the original image files,
annotation files, partition assignments and training
subset manifests.

The package remains provisional pending outstanding
approval and verification requirements.

### 7. Original Dataset References

1. capstone1. scooter, version 1. Roboflow Universe.
   https://universe.roboflow.com/1-rtt72/scooter-etuqi/dataset/1

2. Dataset. Scooters, version 1. Roboflow Universe.
   https://universe.roboflow.com/dataset-elrwz/scooters-5yqtk/dataset/1

### Data Lead Contribution Statement

Roshini served as the Data Lead and performed external
dataset auditing, manual curation, annotation verification,
upright and fallen orientation classification, bounding-box
corrections where necessary, duplicate screening,
dataset partitioning, training subset preparation,
statistical analysis, technical validation and reproducible
dataset packaging.

These contributions concern project-specific data
preparation and annotation work rather than ownership
or original capture of the externally sourced photographs.

Actual model training and subsequent failure analysis
are separate experimental responsibilities that remain
to be completed.
