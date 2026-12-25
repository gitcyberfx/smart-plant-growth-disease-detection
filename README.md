# Smart Plant Growth Monitoring & Disease Detection

A Python computer-vision project for classifying visible plant-leaf conditions from uploaded images. It uses transfer learning with MobileNetV2 and provides a Streamlit demo.

## Current status
This repository contains the application and training pipeline. **A trained model and measured accuracy are not included yet**: they require a labeled dataset and an actual training/evaluation run. Do not present an unmeasured accuracy figure as a result.

## Features
- Upload a leaf image and classify its visible condition.
- Train a CNN-based classifier using MobileNetV2 transfer learning.
- Image resizing, augmentation, model checkpointing and early stopping.
- Save class labels and training history.
- Streamlit interface and command-line prediction.

## Tech stack
Python 3.10/3.11, TensorFlow/Keras, MobileNetV2, Streamlit, Pillow, NumPy.

## Setup
Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

Linux/macOS:
```bash
source .venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset structure
Use a properly licensed dataset. The training script expects:

```text
data/
  train/
    Tomato___healthy/
    Tomato___Early_blight/
    Potato___healthy/
  validation/
    Tomato___healthy/
    Tomato___Early_blight/
    Potato___healthy/
```

Each class folder contains leaf images. Training and validation must have the same class-folder names. Keep an independent test set separate from both folders. The repository does not bundle third-party images; check and acknowledge the dataset license.

## Train
```bash
python -m src.train --data-dir data --output-dir artifacts --epochs 8 --batch-size 16
```

This creates:
- `artifacts/plant_disease_model.keras`
- `artifacts/class_names.json`
- `artifacts/training_history.json`

For low-memory computers, reduce the batch size (for example, `--batch-size 8`).

## Run the app
```bash
streamlit run app.py
```

Upload a clear leaf image in the browser page. The app requires a trained model first.

## CLI prediction
```bash
python -m src.predict --image path/to/leaf.jpg
```

Optional arguments: `--model` and `--classes`.

## Project layout
```text
app.py
requirements.txt
src/
  data.py
  model.py
  train.py
  predict.py
docs/
  project_notes.md
tests/
  test_preprocessing.py
data/       # local dataset; ignored by Git
artifacts/  # local trained model; ignored by Git
```

## Scope and limitations
This version classifies visible leaf-image categories. It does **not** currently measure plant height, growth rate, soil moisture or environmental conditions. Those can be added as future sensor/longitudinal-image modules. A prediction is not a laboratory diagnosis, and confidence is not a guarantee of correctness.

Before reporting results, evaluate on an independent test set and include per-class precision, recall, F1-score and a confusion matrix. Document the dataset source, license, split method and limitations.

## Future work
- Plant growth journal with dated images and visual change tracking.
- Optional IoT sensors for soil moisture, temperature and humidity.
- Plant-specific care recommendations reviewed against agricultural sources.
- Model versioning, deployment and monitoring.
