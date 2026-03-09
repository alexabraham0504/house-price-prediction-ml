"""
House Price Prediction - Model Training Script
================================================
This script loads the housing dataset, performs data preprocessing,
trains a Linear Regression model, evaluates its performance,
and generates visualizations for analysis.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import joblib


# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "housing.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
SCREENSHOTS_DIR = os.path.join(BASE_DIR, "screenshots")

# Ensure output directories exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)


# ──────────────────────────────────────────────
# Step 1: Load the Dataset
# ──────────────────────────────────────────────
def load_dataset(filepath):
    """Load the housing dataset from a CSV file."""
    print("=" * 60)
    print("  HOUSE PRICE PREDICTION - MODEL TRAINING")
    print("=" * 60)

    print(f"\n📂 Loading dataset from: {filepath}")
    df = pd.read_csv(filepath)
    print(f"✅ Dataset loaded successfully! Shape: {df.shape}")
    print(f"\n📋 Column Names: {list(df.columns)}")
    print(f"\n📊 First 5 rows:")
    print(df.head().to_string(index=False))
    return df


# ──────────────────────────────────────────────
# Step 2: Data Cleaning & Preprocessing
# ──────────────────────────────────────────────
def clean_data(df):
    """
    Perform data cleaning:
    - Check for and handle missing values
    - Remove duplicate rows
    - Display dataset statistics
    """
    print("\n" + "─" * 60)
    print("  DATA CLEANING & PREPROCESSING")
    print("─" * 60)

    # Check for missing values
    missing = df.isnull().sum()
    total_missing = missing.sum()
    print(f"\n🔍 Missing values per column:")
    print(missing.to_string())

    if total_missing > 0:
        print(f"\n⚠️  Total missing values found: {total_missing}")
        # Fill numeric columns with median values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
                print(f"   → Filled '{col}' missing values with median: {median_val}")
        print("✅ All missing values handled!")
    else:
        print("✅ No missing values found!")

    # Remove duplicates
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        df.drop_duplicates(inplace=True)
        print(f"🗑️  Removed {duplicates} duplicate rows.")
    else:
        print("✅ No duplicate rows found!")

    # Dataset statistics
    print(f"\n📈 Dataset Statistics:")
    print(df.describe().to_string())

    return df


# ──────────────────────────────────────────────
# Step 3: Feature Selection
# ──────────────────────────────────────────────
def select_features(df):
    """
    Select features for the model.
    Features: rooms, area, location_factor
    Target: price
    """
    print("\n" + "─" * 60)
    print("  FEATURE SELECTION")
    print("─" * 60)

    feature_columns = ["rooms", "area", "location_factor"]
    target_column = "price"

    print(f"\n🎯 Selected Features: {feature_columns}")
    print(f"🏷️  Target Variable: {target_column}")

    X = df[feature_columns]
    y = df[target_column]

    print(f"\n📐 Feature matrix shape: {X.shape}")
    print(f"📐 Target vector shape: {y.shape}")

    return X, y, feature_columns


# ──────────────────────────────────────────────
# Step 4: Train-Test Split
# ──────────────────────────────────────────────
def split_data(X, y, test_size=0.2, random_state=42):
    """Split data into training and testing sets."""
    print("\n" + "─" * 60)
    print("  TRAIN-TEST SPLIT")
    print("─" * 60)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    print(f"\n📊 Split ratio: {int((1 - test_size) * 100)}% Train / {int(test_size * 100)}% Test")
    print(f"   Training samples: {X_train.shape[0]}")
    print(f"   Testing samples:  {X_test.shape[0]}")

    return X_train, X_test, y_train, y_test


# ──────────────────────────────────────────────
# Step 5: Train the Regression Model
# ──────────────────────────────────────────────
def train_model(X_train, y_train):
    """Train a Linear Regression model."""
    print("\n" + "─" * 60)
    print("  MODEL TRAINING")
    print("─" * 60)

    # Scale features for better performance
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Train the model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    print("\n🤖 Model: Linear Regression")
    print("✅ Model trained successfully!")
    print(f"\n📊 Model Coefficients:")
    for feature, coef in zip(X_train.columns, model.coef_):
        print(f"   {feature:20s} → {coef:>12.2f}")
    print(f"   {'Intercept':20s} → {model.intercept_:>12.2f}")

    return model, scaler


# ──────────────────────────────────────────────
# Step 6: Evaluate the Model
# ──────────────────────────────────────────────
def evaluate_model(model, scaler, X_test, y_test):
    """Evaluate the model using MSE and R² Score."""
    print("\n" + "─" * 60)
    print("  MODEL EVALUATION")
    print("─" * 60)

    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print(f"\n📏 Mean Squared Error (MSE):   {mse:>15,.2f}")
    print(f"📏 Root Mean Squared Error:    {rmse:>15,.2f}")
    print(f"📏 R² Score:                   {r2:>15.4f}")

    if r2 >= 0.9:
        print("\n🌟 Excellent! The model explains over 90% of the variance.")
    elif r2 >= 0.7:
        print("\n👍 Good! The model explains over 70% of the variance.")
    else:
        print("\n⚠️  The model may need improvement. Consider more features or a different algorithm.")

    return y_pred, mse, r2


# ──────────────────────────────────────────────
# Step 7: Generate Visualizations
# ──────────────────────────────────────────────
def generate_visualizations(df, y_test, y_pred, feature_columns):
    """Generate and save visualizations for the analysis."""
    print("\n" + "─" * 60)
    print("  GENERATING VISUALIZATIONS")
    print("─" * 60)

    # Set the visual style
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({
        "figure.facecolor": "#0f0f1a",
        "axes.facecolor": "#1a1a2e",
        "axes.edgecolor": "#333366",
        "axes.labelcolor": "#e0e0ff",
        "text.color": "#e0e0ff",
        "xtick.color": "#c0c0e0",
        "ytick.color": "#c0c0e0",
        "grid.color": "#2a2a4a",
        "font.size": 12,
    })

    # ── Visualization 1: Price Distribution ──
    print("\n📊 Generating: Price Distribution Histogram...")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(df["price"], bins=20, color="#7c4dff", edgecolor="#b388ff", alpha=0.85, linewidth=1.2)
    ax.set_title("House Price Distribution", fontsize=18, fontweight="bold", pad=15, color="#e0e0ff")
    ax.set_xlabel("Price (₹)", fontsize=14)
    ax.set_ylabel("Frequency", fontsize=14)
    ax.axvline(df["price"].mean(), color="#ff6e40", linestyle="--", linewidth=2, label=f'Mean: ₹{df["price"].mean():,.0f}')
    ax.axvline(df["price"].median(), color="#69f0ae", linestyle="--", linewidth=2, label=f'Median: ₹{df["price"].median():,.0f}')
    ax.legend(fontsize=11, facecolor="#1a1a2e", edgecolor="#333366", labelcolor="#e0e0ff")
    plt.tight_layout()
    filepath1 = os.path.join(SCREENSHOTS_DIR, "data_analysis.png")
    fig.savefig(filepath1, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"   ✅ Saved → {filepath1}")

    # ── Visualization 2: Feature Correlation Heatmap ──
    print("📊 Generating: Feature Correlation Heatmap...")
    fig, ax = plt.subplots(figsize=(10, 8))
    corr_matrix = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    cmap = sns.diverging_palette(250, 30, l=65, s=90, as_cmap=True)
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        center=0,
        vmin=-1, vmax=1,
        square=True,
        linewidths=2,
        linecolor="#0f0f1a",
        cbar_kws={"shrink": 0.8, "label": "Correlation"},
        annot_kws={"size": 13, "weight": "bold", "color": "#ffffff"},
        ax=ax
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=18, fontweight="bold", pad=15, color="#e0e0ff")
    ax.tick_params(axis='x', rotation=45)
    ax.tick_params(axis='y', rotation=0)
    plt.tight_layout()
    filepath2 = os.path.join(SCREENSHOTS_DIR, "model_training.png")
    fig.savefig(filepath2, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"   ✅ Saved → {filepath2}")

    # ── Visualization 3: Prediction vs Actual ──
    print("📊 Generating: Prediction vs Actual Plot...")
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(
        y_test, y_pred,
        c=y_pred, cmap="cool", alpha=0.8, s=100,
        edgecolors="#ffffff", linewidths=0.8, zorder=5
    )

    # Perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot(
        [min_val, max_val], [min_val, max_val],
        color="#ff6e40", linestyle="--", linewidth=2.5,
        label="Perfect Prediction", zorder=4
    )

    ax.set_title("Predicted vs Actual House Prices", fontsize=18, fontweight="bold", pad=15, color="#e0e0ff")
    ax.set_xlabel("Actual Price (₹)", fontsize=14)
    ax.set_ylabel("Predicted Price (₹)", fontsize=14)
    ax.legend(fontsize=12, facecolor="#1a1a2e", edgecolor="#333366", labelcolor="#e0e0ff")
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
    cbar.set_label("Predicted Price (₹)", fontsize=12, color="#e0e0ff")
    cbar.ax.yaxis.set_tick_params(color="#e0e0ff")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#e0e0ff")
    plt.tight_layout()
    filepath3 = os.path.join(SCREENSHOTS_DIR, "prediction_output.png")
    fig.savefig(filepath3, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"   ✅ Saved → {filepath3}")

    print("\n✅ All visualizations generated successfully!")


# ──────────────────────────────────────────────
# Step 8: Save the Model
# ──────────────────────────────────────────────
def save_model(model, scaler):
    """Save the trained model and scaler to disk."""
    print("\n" + "─" * 60)
    print("  SAVING MODEL")
    print("─" * 60)

    model_path = os.path.join(MODEL_DIR, "house_price_model.pkl")
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    print(f"\n💾 Model saved  → {model_path}")
    print(f"💾 Scaler saved → {scaler_path}")


# ──────────────────────────────────────────────
# Main Pipeline
# ──────────────────────────────────────────────
def main():
    """Execute the complete ML training pipeline."""
    try:
        # 1. Load data
        df = load_dataset(DATASET_PATH)

        # 2. Clean data
        df = clean_data(df)

        # 3. Select features
        X, y, feature_columns = select_features(df)

        # 4. Split data
        X_train, X_test, y_train, y_test = split_data(X, y)

        # 5. Train model
        model, scaler = train_model(X_train, y_train)

        # 6. Evaluate model
        y_pred, mse, r2 = evaluate_model(model, scaler, X_test, y_test)

        # 7. Generate visualizations
        generate_visualizations(df, y_test, y_pred, feature_columns)

        # 8. Save model
        save_model(model, scaler)

        # ── Summary ──
        print("\n" + "=" * 60)
        print("  TRAINING COMPLETE ✅")
        print("=" * 60)
        print(f"  📏 MSE:       {mse:>15,.2f}")
        print(f"  📏 R² Score:  {r2:>15.4f}")
        print(f"  📊 Plots saved to: {SCREENSHOTS_DIR}")
        print(f"  💾 Model saved to: {MODEL_DIR}")
        print("=" * 60)

    except FileNotFoundError:
        print(f"\n❌ Error: Dataset not found at '{DATASET_PATH}'")
        print("   Please ensure 'housing.csv' is in the 'dataset/' folder.")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
