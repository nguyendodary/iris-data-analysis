"""
Iris Dataset Analysis Project
=============================
A comprehensive data analysis of the Iris dataset using pandas, matplotlib, seaborn, and sklearn.
"""

import os
import sys
import matplotlib
matplotlib.use("Agg")
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris


OUTPUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "."


# =============================================================================
# Step 1: Load Data
# =============================================================================

def load_iris_data():
    """Load the Iris dataset and convert it to a pandas DataFrame."""
    iris = load_iris()
    feature_names = iris.feature_names
    df = pd.DataFrame(iris.data, columns=feature_names)
    df["target"] = iris.target
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
    return df


# =============================================================================
# Step 2: Explore Data
# =============================================================================

def explore_data(df):
    """Print basic information about the dataset."""
    print("=" * 60)
    print("DATASET EXPLORATION")
    print("=" * 60)

    print("\n--- First 5 Rows ---")
    print(df.head())

    print(f"\n--- Dataset Shape ---")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

    print(f"\n--- Dataset Info ---")
    print(df.info())

    print(f"\n--- Target Distribution ---")
    print(df["species"].value_counts())


# =============================================================================
# Step 3: Data Visualization
# =============================================================================

def create_pairplot(df):
    """Create a seaborn pairplot colored by species."""
    print("\nGenerating pairplot...")
    g = sns.pairplot(
        df,
        hue="species",
        markers=["o", "s", "D"],
        palette="Set1",
        plot_kws={"alpha": 0.7, "s": 60},
    )
    g.fig.suptitle("Iris Dataset - Pairwise Feature Relationships", y=1.02, fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "iris_pairplot.png"), dpi=150, bbox_inches="tight")
    print("Pairplot saved as 'iris_pairplot.png'")
    plt.close()


def create_correlation_heatmap(df):
    """Create a heatmap of feature correlations."""
    print("\nGenerating correlation heatmap...")
    feature_cols = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
    corr_matrix = df[feature_cols].corr()

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        corr_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
        square=True,
        vmin=-1,
        vmax=1,
    )
    plt.title("Iris Dataset - Feature Correlation Heatmap", fontsize=14, pad=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "iris_correlation_heatmap.png"), dpi=150, bbox_inches="tight")
    print("Correlation heatmap saved as 'iris_correlation_heatmap.png'")
    plt.close()


# =============================================================================
# Step 4: Statistical Analysis
# =============================================================================

def statistical_analysis(df):
    """Calculate and display grouped statistics by species."""
    print("\n" + "=" * 60)
    print("STATISTICAL ANALYSIS BY SPECIES")
    print("=" * 60)

    feature_cols = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
    grouped = df.groupby("species")[feature_cols]

    print("\n--- Mean Values ---")
    print(grouped.mean().round(2))

    print("\n--- Standard Deviation ---")
    print(grouped.std().round(2))

    print("\n--- Overall Summary Statistics ---")
    print(df[feature_cols].describe().round(2))


# =============================================================================
# Step 5: Save Processed Data
# =============================================================================

def save_dataset(df, output_path="iris_processed.csv"):
    """Save the processed dataset to a CSV file."""
    full_path = os.path.join(OUTPUT_DIR, output_path)
    df.to_csv(full_path, index=False)
    print(f"\nProcessed dataset saved to '{full_path}'")


# =============================================================================
# Main Execution
# =============================================================================

if __name__ == "__main__":
    sns.set_theme(style="whitegrid")

    df = load_iris_data()

    explore_data(df)

    statistical_analysis(df)

    create_pairplot(df)
    create_correlation_heatmap(df)

    save_dataset(df)

    print("\n" + "=" * 60)
    print("Analysis complete!")
    print("=" * 60)
