# Fraud Detection

This repository contains a machine learning web app for heart disease risk prediction built with FastAPI, scikit-learn, and Jinja2.

## Project Structure

- `dataset/` contains the original dataset and processed train/test CSV files.
- `model/app.py` runs the FastAPI app and serves the prediction UI.
- `model/train_model.py` trains a Random Forest classifier.
- `model/quick_preprocess.py` cleans the raw dataset and creates processed train/test splits.
- `model/templates/index.html` contains the frontend dashboard.
- `model/model.pkl` and `model/scaler.pkl` are the saved model artifacts used by the app.

## Features

- Browser-based input form for clinical values
- `/predict` API endpoint for heart disease risk prediction
- `/health` API endpoint for basic service status
- Pretrained model and scaler included in the repository

## Tech Stack

- Python
- FastAPI
- Jinja2
- scikit-learn
- NumPy
- joblib

## Setup

1. Create and activate a virtual environment.
2. Install dependencies from `model/requirements.txt`.
3. Run the FastAPI app from the `model/` directory.

Example on Windows PowerShell:

```powershell
cd model
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:8000`.

## API

### `GET /`

Serves the web dashboard.

### `GET /health`

Returns basic service information:

```json
{
  "status": "ok",
  "model_type": "RandomForestClassifier",
  "expected_features": 13
}
```

### `POST /predict`

Send JSON with these fields:

- `age`
- `sex`
- `cp`
- `trestbps`
- `chol`
- `fbs`
- `restecg`
- `thalach`
- `exang`
- `oldpeak`
- `slope`
- `ca`
- `thal`

Example request body:

```json
{
  "age": 54,
  "sex": 1,
  "cp": 2,
  "trestbps": 138,
  "chol": 245,
  "fbs": 0,
  "restecg": 1,
  "thalach": 150,
  "exang": 0,
  "oldpeak": 1.2,
  "slope": 1,
  "ca": 1,
  "thal": 2
}
```

## Data Preparation

Run preprocessing from the `model/` directory:

```powershell
cd model
python quick_preprocess.py
```

This reads `dataset/heart_disease_uci.csv` and writes:

- `dataset/heart_train_processed.csv`
- `dataset/heart_test_processed.csv`

## Model Training

Run training from the `model/` directory:

```powershell
cd model
python train_model.py
```

Note: the current training script saves the trained model as `heart_model.pkl`, while the app loads `model.pkl`. The repository already includes `model.pkl` and `scaler.pkl` for running the app.

## Notes

- The repository currently includes a local virtual environment under `model/venv/`.
- The app supports either a 13-feature or legacy 15-feature scaler layout.
