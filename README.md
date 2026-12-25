# Smart Plant Growth Monitoring & Disease Detection

A Python deep-learning prototype that classifies visible plant-leaf conditions from images. It uses MobileNetV2 transfer learning and a Streamlit interface.

## Training status

The project includes an automated PlantVillage training and held-out evaluation workflow. A successful GitHub Actions run publishes the trained model and measured metrics as downloadable workflow artifacts. **Do not quote an accuracy figure until that run has completed successfully.**

## Features

- Classifies leaf images into 38 PlantVillage health/disease categories.
- MobileNetV2 transfer learning with image augmentation.
- Reproducible 80% training / 10% validation / 10% test split.
- Early stopping and learning-rate reduction.
- Held-out evaluation with accuracy, macro precision, macro recall, macro/weighted F1 and per-class report.
- Streamlit image-upload demo and command-line prediction.

## Dataset

Training uses PlantVillage through TensorFlow Datasets. It contains 54,303 leaf images across 38 categories and downloads automatically during training. It is not committed to this repository.

- Dataset documentation: https://www.tensorflow.org/datasets/catalog/plant_village
- Original dataset paper: https://arxiv.org/abs/1511.08060
- Dataset record: https://data.mendeley.com/datasets/tywbtsjrjv/1

Review the dataset's current terms and citation requirements before redistribution or commercial use. This benchmark consists largely of controlled-background leaf images, so test performance may overstate performance on real farm photographs.

## Run locally (Windows PowerShell)

Use Python 3.10 or 3.11. Keep the project and dataset on a drive with sufficient free space.

```powershell
cd D:\
git clone https://github.com/gitcyberfx/smart-plant-growth-disease-detection.git
cd smart-plant-growth-disease-detection
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.train --epochs 5 --batch-size 16
python -m src.evaluate --batch-size 16
streamlit run app.py
```

If PowerShell blocks activation, use Command Prompt and run `.venv\Scripts\activate.bat`. On a lower-memory machine, keep batch size at 8 or 16.

## GitHub Actions training

The workflow at `.github/workflows/train.yml` runs on pushes to `main` when project files change, and can also be started manually from the repository's **Actions** tab. It downloads PlantVillage, trains the model, evaluates the held-out test split, and uploads the `plant-model-results` artifact.

To retrieve results:
1. Open the repository on GitHub.
2. Select **Actions** and open the latest **Train and evaluate plant disease model** run.
3. Check the evaluation summary for measured metrics.
4. Download the `plant-model-results` artifact for the model, class names, training history and evaluation JSON.

## Prediction

After downloading the workflow artifact and placing its `artifacts` folder in the repository root:

```powershell
python -m src.predict --image "D:\path\to\leaf.jpg"
streamlit run app.py
```

## Project structure

```text
app.py
requirements.txt
src/
  data.py
  model.py
  train.py
  evaluate.py
  predict.py
.github/workflows/
  train.yml
artifacts/  # generated; not committed
```

## Honest scope and limitations

This implementation currently performs **leaf-image classification**. It does not yet measure plant height, growth rate, soil moisture, temperature or humidity. Those require time-series images or sensor hardware and should be implemented as separate modules.

A model trained and tested on PlantVillage is a research prototype, not a field-validated diagnostic system. Real-world deployment requires testing on independent field images from different devices, locations, lighting conditions and crop varieties. A prediction score is not a guarantee of correctness; confirm important crop-health decisions with an agricultural expert.

## Research citation

Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv:1511.08060.
