"""
Exploratory Data Analysis for Heart Disease Dataset
Generates professional visualizations and saves them to screenshots/eda/
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set professional plot style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['font.size'] = 11


def load_data(path='data/raw/heart_disease.csv'):
    """Load the heart disease dataset."""
    df = pd.read_csv(path)
    print(f"Dataset shape: {df.shape}")
    return df


def basic_info(df):
    """Print basic dataset information."""
    print("\n" + "=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"\nShape: {df.shape}")
    print(f"\nData types:\n{df.dtypes}")
    print(f"\nMissing values per column:\n{df.isnull().sum()}")
    print(f"\nStatistical summary:\n{df.describe()}")


def handle_missing_values(df):
    """Handle missing values in 'ca' and 'thal' columns."""
    print("\n" + "=" * 60)
    print("HANDLING MISSING VALUES")
    print("=" * 60)
    
    missing_before = df.isnull().sum().sum()
    print(f"Total missing before: {missing_before}")
    
    # Fill numerical missing values with median
    for col in ['ca', 'thal']:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"  Filled '{col}' missing values with median: {median_val}")
    
    missing_after = df.isnull().sum().sum()
    print(f"Total missing after: {missing_after}")
    
    return df


def plot_class_balance(df, save_dir):
    """Plot class distribution of target variable."""
    fig, ax = plt.subplots(figsize=(8, 6))
    counts = df['target'].value_counts().sort_index()
    colors = ['#2ecc71', '#e74c3c']
    bars = ax.bar(['No Disease (0)', 'Disease (1)'], counts.values, color=colors, edgecolor='black')
    
    for bar, count in zip(bars, counts.values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{count}\n({count/len(df)*100:.1f}%)',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_title('Class Balance: Heart Disease Distribution', fontsize=14, fontweight='bold')
    ax.set_ylabel('Number of Patients', fontsize=12)
    ax.set_ylim(0, max(counts.values) * 1.15)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/01_class_balance.png', bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 01_class_balance.png")


def plot_histograms(df, save_dir):
    """Plot histograms of all numerical features."""
    numerical_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, col in enumerate(numerical_cols):
        ax = axes[idx]
        ax.hist(df[df['target']==0][col], bins=20, alpha=0.6, label='No Disease', color='#2ecc71', edgecolor='black')
        ax.hist(df[df['target']==1][col], bins=20, alpha=0.6, label='Disease', color='#e74c3c', edgecolor='black')
        ax.set_title(f'Distribution of {col}', fontsize=12, fontweight='bold')
        ax.set_xlabel(col)
        ax.set_ylabel('Frequency')
        ax.legend()
    
    # Hide the last empty subplot
    axes[5].axis('off')
    
    plt.suptitle('Feature Distributions by Heart Disease Status', fontsize=15, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/02_histograms.png', bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 02_histograms.png")


def plot_correlation_heatmap(df, save_dir):
    """Plot correlation heatmap of all features."""
    fig, ax = plt.subplots(figsize=(12, 10))
    corr = df.corr()
    
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/03_correlation_heatmap.png', bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 03_correlation_heatmap.png")


def plot_categorical_features(df, save_dir):
    """Plot categorical features vs target."""
    categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
    
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    for idx, col in enumerate(categorical_cols):
        ax = axes[idx]
        ct = pd.crosstab(df[col], df['target'])
        ct.plot(kind='bar', ax=ax, color=['#2ecc71', '#e74c3c'], edgecolor='black')
        ax.set_title(f'{col} vs Target', fontsize=11, fontweight='bold')
        ax.set_xlabel(col)
        ax.set_ylabel('Count')
        ax.legend(['No Disease', 'Disease'])
        ax.tick_params(axis='x', rotation=0)
    
    plt.suptitle('Categorical Features vs Heart Disease', fontsize=15, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/04_categorical_features.png', bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 04_categorical_features.png")


def plot_age_distribution(df, save_dir):
    """Detailed age analysis by gender and disease status."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Age distribution by gender
    df_male = df[df['sex']==1]['age']
    df_female = df[df['sex']==0]['age']
    axes[0].hist([df_male, df_female], bins=20, label=['Male', 'Female'],
                 color=['#3498db', '#e91e63'], edgecolor='black')
    axes[0].set_title('Age Distribution by Gender', fontweight='bold')
    axes[0].set_xlabel('Age')
    axes[0].set_ylabel('Frequency')
    axes[0].legend()
    
    # Box plot age vs target
    df.boxplot(column='age', by='target', ax=axes[1], patch_artist=True)
    axes[1].set_title('Age vs Heart Disease Status', fontweight='bold')
    axes[1].set_xlabel('Heart Disease (0=No, 1=Yes)')
    axes[1].set_ylabel('Age')
    plt.suptitle('')
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/05_age_analysis.png', bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: 05_age_analysis.png")


def main():
    """Run complete EDA pipeline."""
    save_dir = 'screenshots/eda'
    os.makedirs(save_dir, exist_ok=True)
    
    # Load data
    df = load_data()
    
    # Basic exploration
    basic_info(df)
    
    # Handle missing values
    df = handle_missing_values(df)
    
    # Save processed data
    os.makedirs('data/processed', exist_ok=True)
    df.to_csv('data/processed/heart_disease_clean.csv', index=False)
    print(f"\n✓ Saved cleaned data to data/processed/heart_disease_clean.csv")
    
    # Generate visualizations
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    plot_class_balance(df, save_dir)
    plot_histograms(df, save_dir)
    plot_correlation_heatmap(df, save_dir)
    plot_categorical_features(df, save_dir)
    plot_age_distribution(df, save_dir)
    
    print("\n" + "=" * 60)
    print("EDA COMPLETE!")
    print("=" * 60)
    print(f"\n✓ All plots saved to: {save_dir}/")
    print(f"✓ Cleaned data saved to: data/processed/heart_disease_clean.csv")


if __name__ == "__main__":
    main()
