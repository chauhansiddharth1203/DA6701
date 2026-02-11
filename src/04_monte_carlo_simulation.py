import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Load data
# -----------------------------
returns = pd.read_excel("data/daily_returns.xlsx")
returns = returns.drop(columns=["Date"])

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

returns = returns[selected_stocks]

# -----------------------------
# Annualized statistics
# -----------------------------
mean_returns = returns.mean() * 252
cov_matrix = returns.cov() * 252

risk_free_rate = 0.065

# -----------------------------
# Monte Carlo Simulation
# -----------------------------
num_portfolios = 10000

results = np.zeros((3, num_portfolios))
weights_record = []

for i in range(num_portfolios):
    weights = np.random.random(len(selected_stocks))
    weights /= np.sum(weights)

    weights_record.append(weights)

    portfolio_return = np.dot(weights, mean_returns)
    portfolio_volatility = np.sqrt(
        np.dot(weights.T, np.dot(cov_matrix, weights))
    )

    sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_volatility

    results[0, i] = portfolio_return
    results[1, i] = portfolio_volatility
    results[2, i] = sharpe_ratio

# -----------------------------
# Convert results to DataFrame
# -----------------------------
results_df = pd.DataFrame(
    results.T,
    columns=["Return", "Volatility", "Sharpe"]
)

# -----------------------------
# Plot Efficient Frontier
# -----------------------------
plt.figure(figsize=(10, 6))
plt.scatter(
    results_df["Volatility"],
    results_df["Return"],
    c=results_df["Sharpe"],
    cmap="viridis",
    alpha=0.7
)
plt.colorbar(label="Sharpe Ratio")
plt.xlabel("Volatility")
plt.ylabel("Expected Return")
plt.title("Efficient Frontier (Monte Carlo Simulation)")
plt.tight_layout()

plt.savefig("outputs/figures/efficient_frontier.png", dpi=300)
plt.close()

print("Efficient Frontier generated and saved.")
