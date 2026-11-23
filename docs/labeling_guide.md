# E-Scooter Detection: Labeling Guide

## Task
Object detection using bounding boxes.

## Classes
0: scooter_upright
1: scooter_fallen

## Upright
- Standing on its wheels
- Supported by its kickstand
- Leaning against a wall while upright
- Being ridden with wheels on the ground

## Fallen
- Lying on its side
- Tipped over with body or handlebar resting on the ground

## Labeling rules
- Draw one box for each identifiable electric scooter
- Do not label bicycles, motorcycles, or strollers
- Use tight boxes around the visible scooter
- Include visible deck, wheels, and handlebars
- Avoid unnecessary background
- Flag ambiguous or heavily obscured scooters for review
- Do not guess the class when orientation is unclear

## YOLO labels
Each annotation uses:
class_id x_center y_center width height

Coordinates must be normalized between 0 and 1.

## Negative images
Scooter-free images are valid negative examples.
Use an empty matching .txt file for each verified negative image.
A missing label file is not proof that an image is negative.

## Quality
Check classes and boxes before exporting.
The Data Lead reviews approximately 10% of annotations.
Verify Roboflow class order against data.yaml before training.
Avoid or blur identifiable faces and license plates before external uploads.
