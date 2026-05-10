"""
Model Training Script for Heart Disease Prediction
Trains Logistic Regression and Random Forest with hyperparameter tuning.
Logs experiments to MLflow and saves the best model.
"""
import os
import json
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve)

import mlflow
import mlflow.sklearn

warnings.filterwarnings('ignore')

# Configuration
DATA_PATH = 'data/processed/heart_disease_clean.csv'
MODEL_DIR = 'models'
PLOTS_DIR = 'screenshots/training'
RANDOM_STATE = 42

NUMERICAL_FEATURES = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
CATEGORICAL_FEATURES = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']


def load_and_split_data(path):
    """Load data and split into train/test."""
    df = pd.read_csv(path)
    X = df.drop('target', axis=1)
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def build_preprocessor():
    """Build the preprocessing pipeline."""
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), NUMERICAL_FEATURES),
        ('cat', 'passthrough', CATEGORICAL_FEATURES)
    ])
    return preprocessor


def evaluate_model(model, X_test, y_test):
    """Compute classification metrics."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_proba)
    }, y_pred, y_proba


def plot_confusion_matrix(y_test, y_pred, model_name, save_path):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Disease', 'Disease'],
                yticklabels=['No Disease', 'Disease'], ax=ax)
    ax.set_title(f'Confusion Matrix - {model_name}', fontweight='bold', fontsize=13)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()


def plot_roc_curve(y_test, y_proba, model_name, save_path):
    """Plot and save ROC curve."""
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {auc:.3f}')
    ax.plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC Curve - {model_name}', fontweight='bold', fontsize=13)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()


def plot_feature_importance(model, feature_names, model_name, save_path):
    """Plot feature importance for tree-based models."""
    if hasattr(model.named_steps['classifier'], 'feature_importances_'):
        importances = model.named_steps['classifier'].feature_importances_
    else:
        importances = np.abs(model.named_steps['classifier'].coef_[0])
    
    indices = np.argsort(importances)[::-1]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(range(len(importances)), importances[indices], color='steelblue', edgecolor='black')
    ax.set_xticks(range(len(importances)))
    ax.set_xticklabels([feature_names[i] for i in indices], rotation=45, ha='right')
    ax.set_title(f'Feature Importance - {model_name}', fontweight='bold', fontsize=13)
    ax.set_ylabel('Importance')
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()


def train_with_mlflow(model_name, model, param_grid, X_train, y_train, X_test, y_test):
    """Train a model with GridSearchCV and log to MLflow."""
    print(f"\n{'='*60}")
    print(f"Training: {model_name}")
    print(f"{'='*60}")
    
    with mlflow.start_run(run_name=model_name) as run:
        # Build full pipeline
        pipeline = Pipeline([
            ('preprocessor', build_preprocessor()),
            ('classifier', model)
        ])
        
        # Grid search with 5-fold CV
        grid = GridSearchCV(
            pipeline, param_grid, cv=5, scoring='roc_auc',
            n_jobs=-1, verbose=1
        )
        grid.fit(X_train, y_train)
        
        # Cross-validation score
        cv_scores = cross_val_score(
            grid.best_estimator_, X_train, y_train, cv=5, scoring='roc_auc'
        )
        
        # Evaluate on test set
        metrics, y_pred, y_proba = evaluate_model(grid.best_estimator_, X_test, y_test)
        metrics['cv_roc_auc_mean'] = cv_scores.mean()
        metrics['cv_roc_auc_std'] = cv_scores.std()
        
        # Print results
        print(f"\nBest Parameters: {grid.best_params_}")
        print(f"\nCross-validation ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        print(f"\nTest Set Metrics:")
        for k, v in metrics.items():
            print(f"  {k:20s}: {v:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['No Disease', 'Disease']))
        
        # Generate plots
        cm_path = f'{PLOTS_DIR}/{model_name}_confusion_matrix.png'
        roc_path = f'{PLOTS_DIR}/{model_name}_roc_curve.png'
        fi_path = f'{PLOTS_DIR}/{model_name}_feature_importance.png'
        
        plot_confusion_matrix(y_test, y_pred, model_name, cm_path)
        plot_roc_curve(y_test, y_proba, model_name, roc_path)
        
        feature_names = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
        plot_feature_importance(grid.best_estimator_, feature_names, model_name, fi_path)
        
        # Log to MLflow
        mlflow.log_params(grid.best_params_)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(cm_path)
        mlflow.log_artifact(roc_path)
        mlflow.log_artifact(fi_path)
        mlflow.sklearn.log_model(grid.best_estimator_, "model")
        
        print(f"\n✓ MLflow Run ID: {run.info.run_id}")
        
        return grid.best_estimator_, metrics


def main():
    """Run the complete training pipeline."""
    # Setup
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    
    # Configure MLflow
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("heart_disease_prediction")
    
    print("=" * 60)
    print("HEART DISEASE PREDICTION - MODEL TRAINING")
    print("=" * 60)
    
    # Load data
    X_train, X_test, y_train, y_test = load_and_split_data(DATA_PATH)
    
    # Define models with hyperparameter grids
    models_config = {
        'LogisticRegression': {
            'model': LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            'params': {
                'classifier__C': [0.01, 0.1, 1.0, 10.0],
                'classifier__solver': ['lbfgs', 'liblinear']
            }
        },
        'RandomForest': {
            'model': RandomForestClassifier(random_state=RANDOM_STATE),
            'params': {
                'classifier__n_estimators': [100, 200],
                'classifier__max_depth': [5, 10, None],
                'classifier__min_samples_split': [2, 5]
            }
        }
    }
    
    # Train all models
    results = {}
    for name, config in models_config.items():
        best_model, metrics = train_with_mlflow(
            name, config['model'], config['params'],
            X_train, y_train, X_test, y_test
        )
        results[name] = {'model': best_model, 'metrics': metrics}
    
    # Compare and select best model
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    comparison_df = pd.DataFrame({
        name: res['metrics'] for name, res in results.items()
    }).T
    print(comparison_df.round(4))
    
    # Pick best by ROC-AUC
    best_name = max(results, key=lambda n: results[n]['metrics']['roc_auc'])
    best_model = results[best_name]['model']
    print(f"\n🏆 Best Model: {best_name}")
    print(f"   ROC-AUC: {results[best_name]['metrics']['roc_auc']:.4f}")
    
    # Save best model
    model_path = f'{MODEL_DIR}/model.pkl'
    joblib.dump(best_model, model_path)
    print(f"\n✓ Best model saved to: {model_path}")
    
    # Save metrics summary
    with open(f'{MODEL_DIR}/metrics.json', 'w') as f:
        json.dump({n: r['metrics'] for n, r in results.items()}, f, indent=2)
    print(f"✓ Metrics saved to: {MODEL_DIR}/metrics.json")
    
    # Save model metadata
    metadata = {
        'best_model': best_name,
        'features': NUMERICAL_FEATURES + CATEGORICAL_FEATURES,
        'numerical_features': NUMERICAL_FEATURES,
        'categorical_features': CATEGORICAL_FEATURES,
        'random_state': RANDOM_STATE
    }
    with open(f'{MODEL_DIR}/model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Metadata saved to: {MODEL_DIR}/model_metadata.json")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print("\nNext: Run 'mlflow ui' to view experiment dashboard")


if __name__ == "__main__":
    main()
