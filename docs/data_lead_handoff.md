> **Historical document.** This file records the earlier campus-collection plan or draft. It is preserved for project history and does not describe the current provisional dataset.
>
> Current documentation: [README_DATA_LEAD.md](../README_DATA_LEAD.md).

# CS 4391 E-Scooter Detection
## Data Lead Handoff - November 13

### Preparation
- Created two-class labeling guide
- Created photo collection instructions
- Created team collection tracker
- Created private Roboflow project
- Prepared YOLO configuration
- Prepared dataset validation and splitting scripts
- Completed pretrained YOLO Colab inference smoke test
- Tested scripts with synthetic data

### Current dataset status
Real campus photos and final labeled dataset are pending.
No scooter-specific model has been trained or evaluated.
The Colab test used a pretrained model and generic sample image.

### Team responsibilities
Roshini: Data Lead
Twisha: YOLO training
Shreya: Baselines and evaluation
Sanvi: Demo, failure analysis, and report

Each member collects approximately 250 original campus photos
and labels their own images.

### Work that can begin immediately
Twisha: training notebook, GPU setup, model configurations,
GitHub repository, and experiment run log.

Shreya: evaluation scripts, pretrained baselines, metrics,
and FPS workflow.

Sanvi: demo structure, failure log, report and slides outline.

Everyone: collect and label original photos.
Use a small temporary dataset v0 to test the pipeline.

### Data Lead tasks when photos arrive
- Verify actual location IDs
- Check duplicates and corrupted images
- Verify Roboflow class ID mapping
- Review approximately 10% of annotations
- Check class distribution
- Prepare location-separated 70/15/15 split
- Freeze final test set before final evaluation

### Later work
- 25%, 50%, 100% training-data experiments
- Dataset statistics
- Failure analysis
- Report dataset and labeling sections
- Presentation slides

### Important
The data.yaml Drive path is a template.
Confirm the actual team Drive location before training.
The final split ratios depend on location group sizes.
The actual dataset still requires validation.
Confirm Drive, GitHub, Roboflow, and Colab sharing access.
