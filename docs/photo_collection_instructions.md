> **Historical document.** This file records the earlier campus-collection plan or draft. It is preserved for project history and does not describe the current provisional dataset.
>
> Current documentation: [dataset_v1_handoff.md](dataset_v1_handoff.md).

# E-Scooter Photo Collection Instructions

## Goal
Each teammate collects approximately 250 original campus photos.
Team members: Roshini, Twisha, Shreya, Sanvi.
Total target: approximately 1000 photos.

## Photo requirements
- Upright and fallen electric scooters
- Different campus locations, angles, distances, and lighting
- Some scooter-free negative examples
- Avoid large numbers of nearly identical photos
- Use original campus photos, not downloaded internet images
- Avoid identifiable faces and license plates in external uploads

## Location IDs
Agree on the location IDs as a team before collecting.
Use the same ID for the same physical campus area.
Do not use the same ID for different physical locations.
Record actual locations in collection_tracker.csv.

## File naming
Use:
locNN_light_contributor_####.jpg

Examples:
loc01_day_roshini_0001.jpg
loc01_dusk_twisha_0001.jpg
loc02_day_shreya_0001.jpg
loc03_night_sanvi_0001.jpg

Keep the location ID at the beginning.
Never reuse an image basename, even with a different extension.

## Labeling
Each teammate labels their own photos in Roboflow.
Classes in our local configuration:
0: scooter_upright
1: scooter_fallen

Verify Roboflow's actual exported class order before training.

Every image needs a matching YOLO .txt label file.
For verified scooter-free images, use an empty .txt file.
Missing labels must not automatically be treated as negatives.

Keep original photos separate from labeled exports.
Place exported images in data/labeled/images.
Place matching labels in data/labeled/labels.

## Data Lead
- Check duplicate and corrupted images
- Review approximately 10% of annotations
- Check class balance
- Prepare a location-separated 70/15/15 split
- Keep the final test set untouched after freezing
