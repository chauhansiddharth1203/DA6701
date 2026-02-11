import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Load data
# -----------------------------
returns = pd.read_excel("data/daily_returns.xlsx").drop(columns=["Date"])

selected_stocks = [
    "HDFCBANK", "TCS", "MARUTI", "ITC", "NESTLEIND",
    "RELIANCE", "POWERGRID", "SUNPHARMA", "TATASTEEL", "DMART"
]

returns = returns[selected_stocks]

mean_returns = returns.mean() * 252
cov_matrix = returns.cov() * 252
risk_free_rate = 0.065

# -----------------------------
# Monte Carlo Simulation
# -----------------------------
num_portfolios = 10000
results = []
weights_list = []

for _ in range(num_portfolios):
    weights = np.random.random(len(selected_stocks))
    weights /= np.sum(weights)

    ret = np.dot(weights, mean_returns)
    vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    sharpe = (ret - risk_free_rate) / vol

    results.append([ret, vol, sharpe])
    weights_list.append(weights)

results_df = pd.DataFrame(results, columns=["Return", "Volatility", "Sharpe"])

# -----------------------------
# Identify optimal portfolios
# -----------------------------
gmv_idx = results_df["Volatility"].idxmin()
max_sharpe_idx = results_df["Sharpe"].idxmax()

gmv = results_df.loc[gmv_idx]
max_sharpe = results_df.loc[max_sharpe_idx]

# -----------------------------
# Plot Efficient Frontier
# -----------------------------
plt.figure(figsize=(10, 6))
plt.scatter(
    results_df["Volatility"],
    results_df["Return"],
    c=results_df["Sharpe"],
    cmap="viridis",
    alpha=0.6
)
plt.colorbar(label="Sharpe Ratio")

# Highlight GMV
plt.scatter(
    gmv["Volatility"],
    gmv["Return"],
    color="red",
    marker="*",
    s=250,
    label="Global Minimum Variance"
)

# Highlight Max Sharpe
plt.scatter(
    max_sharpe["Volatility"],
    max_sharpe["Return"],
    color="blue",
    marker="*",
    s=250,
    label="Maximum Sharpe Ratio"
)

plt.xlabel("Volatility")
plt.ylabel("Expected Return")
plt.title("Efficient Frontier with Optimal Portfolios")
plt.legend()
plt.tight_layout()

plt.savefig("outputs/figures/efficient_frontier_with_optimal_points.png", dpi=300)
plt.close()

print("Efficient Frontier with GMV and Max Sharpe highlighted saved.")
