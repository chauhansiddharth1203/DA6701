import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Load data
# -----------------------------
returns = pd.read_excel("data/daily_returns.xlsx").drop(columns=["Date"])

selected_stocks = [
    "HDFCBANK",
    "TCS",
    "MARUTI",
    "ITC",
    "NESTLEIND",
    "RELIANCE",
    "POWERGRID",
    "SUNPHARMA",
    "TATASTEEL",
    "DMART"
]

returns_selected = returns[selected_stocks]

# -----------------------------
# Correlation matrix
# -----------------------------
corr_matrix = returns_selected.corr()

# -----------------------------
# Plot heatmap
# -----------------------------
plt.figure(figsize=(8, 6))
sns.heatmap(
    corr_matrix,
    annot=True,
    cmap="coolwarm",
    center=0,
    linewidths=0.5,
    fmt=".2f"
)

plt.title("Correlation Matrix of Selected 10 Stocks")
plt.tight_layout()

plt.savefig("outputs/figures/correlation_heatmap_selected_10.png", dpi=300)
plt.close()

print("10-stock correlation heatmap saved.")
