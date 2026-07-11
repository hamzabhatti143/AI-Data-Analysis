"""
visualization.py
Generates a meaningful chart from the dataset (Step 4 requirement).
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["figure.autolayout"] = True


def generate_chart(df: pd.DataFrame, output_dir: str = "charts") -> str:
    """
    Generate one meaningful chart depending on the dataset's shape,
    save it as a PNG, and return the file path.
    """
    os.makedirs(output_dir, exist_ok=True)
    chart_path = os.path.join(output_dir, "chart.png")

    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    plt.figure(figsize=(9, 6))

    if "Category" in df.columns and "Sales" in df.columns:
        data = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
        colors = plt.cm.viridis_r([i / max(len(data) - 1, 1) for i in range(len(data))])
        bars = plt.bar(data.index, data.values, color=colors, edgecolor="black")
        plt.title("Total Sales by Category", fontsize=14, fontweight="bold")
        plt.xlabel("Category")
        plt.ylabel("Total Sales (PKR)")
        plt.xticks(rotation=30, ha="right")
        for bar in bars:
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                      f"{bar.get_height():,.0f}", ha="center", va="bottom", fontsize=9)

    elif categorical_cols:
        col = categorical_cols[0]
        data = df[col].value_counts()
        plt.bar(data.index.astype(str), data.values, color="#4C72B0", edgecolor="black")
        plt.title(f"Distribution of {col}", fontsize=14, fontweight="bold")
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.xticks(rotation=30, ha="right")

    elif numeric_cols:
        col = numeric_cols[0]
        plt.hist(df[col].dropna(), bins=15, color="#55A868", edgecolor="black")
        plt.title(f"Distribution of {col}", fontsize=14, fontweight="bold")
        plt.xlabel(col)
        plt.ylabel("Frequency")

    else:
        plt.close()
        raise ValueError("Dataset has no suitable columns to chart.")

    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(chart_path, dpi=150)
    plt.close()

    return chart_path
