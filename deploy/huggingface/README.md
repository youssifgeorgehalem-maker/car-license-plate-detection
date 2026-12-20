---
title: CSE281 Car License Plate Detection
emoji: 🚘
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
app_file: app/app.py
python_version: 3.13
pinned: false
---

# Car License Plate Detection

Public demonstration of the CSE281 classical image-processing project from
Alamein International University. Upload a car photo to see Pipeline C's
plate box and its grayscale, Sobel-x, threshold, and morphology stages.

The app also lets visitors compare the final pipeline with Pipelines A/B and
two thresholding baselines. It uses no machine learning and does not run OCR.

Pipeline C reached F1 0.399 on the development set and 0.310 on the single
held-out test evaluation. It can miss small or angled plates and can merge
plate edges with nearby car-body edges.

