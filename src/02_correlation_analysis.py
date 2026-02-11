import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Load data
# -----------------------------
returns = pd.read_excel("data/daily_returns.xlsx")

# Drop Date column
returns = returns.drop(columns=["Date"])

# -----------------------------
# Correlation matrix
# -----------------------------
corr_matrix = returns.corr()

# -----------------------------
# Plot heatmap
# -----------------------------
plt.figure(figsize=(14, 10))
sns.heatmap(
    corr_matrix,
    cmap="coolwarm",
    center=0,
    linewidths=0.5,
    cbar_kws={"label": "Correlation"}
)

plt.title("Correlation Matrix of Stock Returns")
plt.tight_layout()

# Save figure
plt.savefig("outputs/figures/correlation_heatmap_all_stocks.png", dpi=300)
plt.close()

print("Correlation heatmap saved to outputs/figures/")
