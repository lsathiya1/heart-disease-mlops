"""
Heart Disease Dataset Downloader
Downloads the UCI Heart Disease dataset and saves to data/raw/heart_disease.csv
"""
import os
import pandas as pd
from ucimlrepo import fetch_ucirepo


def download_heart_disease_data():
    """Download Heart Disease dataset from UCI ML Repository."""
    print("Fetching Heart Disease dataset from UCI ML Repository...")
    
    # Create directory if it doesn't exist
    os.makedirs('data/raw', exist_ok=True)
    
    # Fetch dataset (id=45 is Heart Disease)
    heart_disease = fetch_ucirepo(id=45)
    
    # Get features and target
    X = heart_disease.data.features
    y = heart_disease.data.targets
    
    # Combine into single DataFrame
    df = pd.concat([X, y], axis=1)
    
    # Convert target: original has values 0-4 (severity), 
    # we make it binary: 0 = no disease, 1 = disease
    df['num'] = (df['num'] > 0).astype(int)
    df.rename(columns={'num': 'target'}, inplace=True)
    
    # Save to CSV
    output_path = 'data/raw/heart_disease.csv'
    df.to_csv(output_path, index=False)
    
    print(f"\n✓ Dataset saved successfully!")
    print(f"  Path: {output_path}")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    print(f"\nFirst 5 rows:")
    print(df.head())
    print(f"\nClass distribution:")
    print(df['target'].value_counts())
    
    return df


if __name__ == "__main__":
    download_heart_disease_data()
