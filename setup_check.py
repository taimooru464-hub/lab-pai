"""
AI Programming Lab 1 - Project Setup
-------------------------------------
This script verifies that the environment has been configured correctly
by importing each required library, printing its version, and running a
small demonstration with each one (NumPy, Pandas, Matplotlib, scikit-learn).
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # safe backend for headless / notebook environments
import matplotlib.pyplot as plt
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score


def check_versions():
    print("=" * 50)
    print("AI Programming Lab 1 - Environment Check")
    print("=" * 50)
    print(f"Python version      : {sys.version.split()[0]}")
    print(f"NumPy version       : {np.__version__}")
    print(f"Pandas version      : {pd.__version__}")
    print(f"Matplotlib version  : {matplotlib.__version__}")
    print(f"scikit-learn version: {sklearn.__version__}")
    print("=" * 50)


def demo_numpy():
    print("\n[NumPy] Creating a random array and computing statistics...")
    rng = np.random.default_rng(seed=42)
    arr = rng.normal(loc=50, scale=10, size=1000)
    print(f"  Mean   : {arr.mean():.2f}")
    print(f"  Std Dev: {arr.std():.2f}")
    print(f"  Min/Max: {arr.min():.2f} / {arr.max():.2f}")
    return arr


def demo_pandas(arr):
    print("\n[Pandas] Building a DataFrame from the NumPy array...")
    df = pd.DataFrame({
        "value": arr,
        "category": np.where(arr > arr.mean(), "above_avg", "below_avg"),
    })
    print(df.head())
    print("\n  Group summary:")
    print(df.groupby("category")["value"].agg(["count", "mean"]))
    return df


def demo_matplotlib(df):
    print("\n[Matplotlib] Plotting a histogram of the data...")
    plt.figure(figsize=(6, 4))
    plt.hist(df["value"], bins=30, color="steelblue", edgecolor="black")
    plt.title("Distribution of Sample Data")
    plt.xlabel("Value")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig("outputs/histogram.png")
    print("  Saved plot to outputs/histogram.png")


def demo_sklearn(df):
    print("\n[scikit-learn] Fitting a simple Linear Regression model...")
    X = df.index.values.reshape(-1, 1)
    y = df["value"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    score = r2_score(y_test, predictions)
    print(f"  R^2 score on test set: {score:.4f}")


def main():
    check_versions()
    arr = demo_numpy()
    df = demo_pandas(arr)

    import os
    os.makedirs("outputs", exist_ok=True)
    demo_matplotlib(df)

    demo_sklearn(df)

    print("\nEnvironment setup verified successfully.")


if __name__ == "__main__":
    main()
