> **Historical document.** This file records the earlier campus-collection plan or draft. It is preserved for project history and does not describe the current provisional dataset.
>
> Current documentation: [data_lead_slides_v1.md](data_lead_slides_v1.md).

# Data Lead Presentation Slides
## E-Scooter Detection

### Slide 1 — Problem and Motivation

**On-slide content**
- Fallen scooters can obstruct campus pathways.
- The project detects scooters and distinguishes upright from fallen.
- Fine-tuned YOLO is the proposed detection approach.

**Speaker notes**
Our goal is to identify scooters in campus images and distinguish normally parked scooters from fallen scooters that may obstruct pedestrian access.

### Slide 2 — Dataset Collection

**On-slide content**
- Target: approximately 1,000 campus photos.
- Four contributors, approximately 250 photos each.
- Variation in location, lighting, angle, and distance.
- Negative examples include bicycles and motorcycles.

**Speaker notes**
We planned a diverse collection process to help the detector handle different campus environments. The final dataset size will be reported after verification and approval.

**Figure needed:** Approved example images from the real dataset.

### Slide 3 — Annotation Methodology

**On-slide content**
- Two classes: scooter_upright and scooter_fallen.
- One tight bounding box per scooter.
- Consistent rules for ambiguous orientations.
- Independent 10% annotation cross-check.

**Speaker notes**
We use a shared labeling guide to maintain consistency. The independent review is intended to identify disagreements in class assignments and box placement.

**Figure needed:** Verified annotated examples for both classes.

### Slide 4 — Dataset Splitting and Quality Control

**On-slide content**
- Location-based 70/15/15 train/validation/test split.
- Keep images from the same location together.
- Freeze the test set before final evaluation.
- Validate annotations and check for duplicates.

**Speaker notes**
Splitting by location helps reduce leakage from visually similar photographs. Our preparation scripts were tested using synthetic data, and the final real-data split will be validated before training.

**Figure needed:** Final dataset counts by split.

### Slide 5 — Data-Fraction Ablation

**On-slide content**
- Compare 25%, 50%, and 100% of training data.
- Keep model and training settings consistent.
- Measure how dataset size affects detection performance.

**Speaker notes**
This experiment isolates the impact of training data quantity. The subset preparation pipeline has been tested, while actual training and results depend on the approved dataset.

**Figure needed:** Validation mAP versus training-data fraction.

### Presentation Notes

Replace all pending figures and numerical results with verified project outputs before final submission. Do not present synthetic test results as model performance.
