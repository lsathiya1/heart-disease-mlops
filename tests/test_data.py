"""Unit tests for data download and preprocessing."""
import os
import pandas as pd
import pytest


def test_processed_data_exists():
    """Verify the cleaned dataset exists."""
    assert os.path.exists('data/processed/heart_disease_clean.csv'), \
        "Processed data file not found"


def test_data_has_correct_columns():
    """Verify dataset has all required columns."""
    df = pd.read_csv('data/processed/heart_disease_clean.csv')
    expected_cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                     'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
    assert list(df.columns) == expected_cols, f"Columns mismatch: {df.columns.tolist()}"


def test_no_missing_values():
    """Verify no missing values in cleaned data."""
    df = pd.read_csv('data/processed/heart_disease_clean.csv')
    assert df.isnull().sum().sum() == 0, "Found missing values in cleaned data"


def test_target_is_binary():
    """Verify target column has only 0 and 1."""
    df = pd.read_csv('data/processed/heart_disease_clean.csv')
    unique_targets = sorted(df['target'].unique().tolist())
    assert unique_targets == [0, 1], f"Target should be binary, got: {unique_targets}"


def test_dataset_size():
    """Verify dataset has reasonable size (303 rows)."""
    df = pd.read_csv('data/processed/heart_disease_clean.csv')
    assert df.shape[0] == 303, f"Expected 303 rows, got {df.shape[0]}"
    assert df.shape[1] == 14, f"Expected 14 columns, got {df.shape[1]}"


def test_age_range_valid():
    """Verify age values are in plausible range."""
    df = pd.read_csv('data/processed/heart_disease_clean.csv')
    assert df['age'].min() >= 0, "Age cannot be negative"
    assert df['age'].max() <= 120, "Age unrealistically high"


def test_sex_is_binary():
    """Verify sex column is 0 or 1."""
    df = pd.read_csv('data/processed/heart_disease_clean.csv')
    assert set(df['sex'].unique()).issubset({0, 1}), "Sex should be 0 or 1"
