# Stress Prediction

A machine learning pipeline for real-time stress detection using wearable sensor data. Trained on the [WESAD dataset](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection) and served via a FastAPI microservice designed to integrate with smartwatch applications.

## Overview

The system classifies 60-second sensor windows as **stress** or **non-stress** using heart rate, heart rate variability (HRV), skin temperature, and accelerometer features extracted from wearable sensors. The trained model is an `ExtraTreesClassifier` and achieves subject-independent evaluation via Leave-One-Subject-Out (LOSO) cross-validation.

## Project Structure

```
stress_prediction/
├── features.py            # Shared feature extraction (BVP→HR, HRV, temp, acc)
├── train_model.py         # Model training on WESAD dataset
├── inference.py           # StressPredictor class for local inference
├── requirements.txt       # Training/inference dependencies
├── wesad_features_v3.csv  # Pre-extracted feature dataset
│
├── stress_model/          # Trained model artifacts
│   ├── stress_model.joblib
│   ├── scaler.joblib
│   ├── imputer.joblib
│   ├── metadata.json
│   ├── class_stats.json
│   └── feature_importance.csv
│
├── ml_service/            # FastAPI inference microservice
│   ├── inference_api.py
│   └── requirements.txt
│
└── WESAD/                 # Raw dataset (not included in repo)
    └── S{id}/
        ├── S{id}.pkl
        ├── S{id}_quest.csv
        └── ...
```

> **Note:** The raw WESAD `.pkl` files are not included due to size/licensing. Download the dataset from the [UCI ML Repository](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection) and place subject folders under `WESAD/`.

## Features

40 features are extracted from each 60-second window across four sensor modalities:

| Modality | Features |
|---|---|
| **Heart Rate** | mean, std, min, max, median, range, CV |
| **HRV** | RMSSD, SDNN, SDSD, pNN20, pNN50, mean IBI, CV IBI |
| **Skin Temperature** | mean, std, min, max, median, range, slope |
| **Accelerometer** | magnitude stats, per-axis stats, jerk mean/std, energy, activity level |

Top predictors (by feature importance): `hrv_pnn20`, `acc_jerk_mean`, `hr_max`, `acc_z_mean`, `hr_mean`.

## Setup

### Prerequisites

- Python 3.9+
- WESAD dataset (for training only)

### Install dependencies

**Training / local inference:**
```bash
pip install -r requirements.txt
```

**API service:**
```bash
pip install -r ml_service/requirements.txt
```

## Usage

### Train the model

Requires the WESAD dataset placed under `./WESAD/`.

```bash
python train_model.py
```

This performs LOSO cross-validation across 15 subjects (S2–S17) and saves the best model to `./stress_model/`.

### Run inference locally

```python
from inference import StressPredictor

predictor = StressPredictor(model_dir="./stress_model")

result = predictor.predict(
    heart_rate=[72, 73, 74, ...],       # ~60 values (1 per second)
    skin_temperature=[33.1, 33.2, ...], # optional
    accelerometer={"x": [...], "y": [...], "z": [...], "samplingRateHz": 25},  # optional
    steps=12                            # optional, steps in window
)

print(result["label"])       # "stress" or "non_stress"
print(result["confidence"])  # 0.0 – 1.0
print(result["stress_score"])
```

### Start the API service

```bash
cd ml_service
uvicorn inference_api:app --host 0.0.0.0 --port 8001
```

The API will be available at `http://localhost:8001`. Interactive docs at `http://localhost:8001/docs`.

#### POST `/predict`

```json
{
  "heartRate": [72, 73, 75, 74, ...],
  "skinTemperature": [33.1, 33.2, 33.0, ...],
  "accelerometer": {
    "x": [...], "y": [...], "z": [...],
    "samplingRateHz": 25
  },
  "steps": 10
}
```

**Response:**
```json
{
  "prediction": 1,
  "label": "stress",
  "confidence": 0.82,
  "stress_score": 0.82,
  "probabilities": {
    "non_stress": 0.18,
    "stress": 0.82
  }
}
```

## Model Details

| Property | Value |
|---|---|
| Algorithm | ExtraTreesClassifier |
| Mode | Binary (stress / non-stress) |
| Window size | 60 seconds |
| Step size | 30 seconds (50% overlap) |
| Validation | Leave-One-Subject-Out (LOSO) |
| Subjects | 15 (S2–S17, excluding S12) |
| Label source | WESAD protocol (TSST stress induction) |

## Dataset

[WESAD (Wearable Stress and Affect Detection)](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection) — Schmidt et al., 2018.

The dataset uses the **RespiBAN** chest device for ground-truth labels and the **Empatica E4** wrist device for sensor signals (BVP, EDA, temperature, accelerometer). This project uses wrist-device signals only to simulate smartwatch deployment.

## License

This project is for research and educational purposes. The WESAD dataset is subject to its own [terms of use](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection).
