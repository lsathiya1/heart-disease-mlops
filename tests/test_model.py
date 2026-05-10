"""Unit tests for the trained model."""
import os
import json
import joblib
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def model():
    """Load the trained model."""
    return joblib.load('models/model.pkl')


@pytest.fixture
def sample_input():
    """Create a sample input for prediction."""
    return pd.DataFrame([{
        'age': 63, 'sex': 1, 'cp': 1, 'trestbps': 145, 'chol': 233,
        'fbs': 1, 'restecg': 2, 'thalach': 150, 'exang': 0,
        'oldpeak': 2.3, 'slope': 3, 'ca': 0.0, 'thal': 6.0
    }])


def test_model_file_exists():
    """Verify model file exists."""
    assert os.path.exists('models/model.pkl'), "Model file not found"


def test_metrics_file_exists():
    """Verify metrics file exists."""
    assert os.path.exists('models/metrics.json'), "Metrics file not found"


def test_model_loads(model):
    """Verify model loads successfully."""
    assert model is not None


def test_model_predicts_correct_shape(model, sample_input):
    """Verify model predict returns correct shape."""
    pred = model.predict(sample_input)
    assert pred.shape == (1,), f"Expected shape (1,), got {pred.shape}"


def test_model_prediction_is_binary(model, sample_input):
    """Verify prediction is 0 or 1."""
    pred = model.predict(sample_input)[0]
    assert pred in [0, 1], f"Expected 0 or 1, got {pred}"


def test_model_proba_sums_to_one(model, sample_input):
    """Verify probability outputs sum to 1."""
    proba = model.predict_proba(sample_input)
    assert np.isclose(proba.sum(), 1.0), f"Probabilities sum to {proba.sum()}"


def test_model_proba_in_valid_range(model, sample_input):
    """Verify probabilities are between 0 and 1."""
    proba = model.predict_proba(sample_input)[0]
    assert all(0 <= p <= 1 for p in proba), f"Invalid probabilities: {proba}"


def test_model_meets_accuracy_threshold():
    """Verify model meets minimum accuracy threshold (80%)."""
    with open('models/metrics.json', 'r') as f:
        metrics = json.load(f)
    
    best_model_name = max(metrics, key=lambda n: metrics[n]['roc_auc'])
    accuracy = metrics[best_model_name]['accuracy']
    assert accuracy >= 0.80, f"Best model accuracy {accuracy} is below threshold 0.80"


def test_model_meets_roc_auc_threshold():
    """Verify model meets minimum ROC-AUC threshold (0.85)."""
    with open('models/metrics.json', 'r') as f:
        metrics = json.load(f)
    
    best_model_name = max(metrics, key=lambda n: metrics[n]['roc_auc'])
    roc_auc = metrics[best_model_name]['roc_auc']
    assert roc_auc >= 0.85, f"Best model ROC-AUC {roc_auc} below threshold 0.85"
