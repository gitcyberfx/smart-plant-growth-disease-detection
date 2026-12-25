# Project Notes

## Problem statement
Plant diseases can affect crop quality and yield. This project explores an image-based workflow to classify visible leaf conditions and make an initial screening result available through a simple web interface.

## Workflow
1. Obtain a properly licensed labeled leaf-image dataset.
2. Create training and validation splits; retain a separate untouched test set.
3. Resize images to 224 x 224 and apply training-time augmentation.
4. Use MobileNetV2 transfer learning for image feature extraction and classification.
5. Evaluate on independent test images with precision, recall, F1-score and a confusion matrix.
6. Serve predictions through Streamlit.

## Current implementation boundary
The repository currently implements leaf-image classification. It does not yet include sensor-based monitoring, plant height measurement, growth-rate estimation or a longitudinal growth journal. Those are possible future modules.

## Reporting guidance
Record the dataset source and license, class distribution, split strategy, training configuration and evaluation results. Do not claim an accuracy value until the model has been trained and evaluated on data not used for training or tuning.
