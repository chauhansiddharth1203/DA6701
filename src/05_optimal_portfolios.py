import numpy as np
import pandas as pd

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

# Annualized statistics
mean_returns = returns.mean() * 252
cov_matrix = returns.cov() * 252
risk_free_rate = 0.065

# -----------------------------
# Monte Carlo simulation
# -----------------------------
num_portfolios = 10000

results = []
weights_list = []

for _ in range(num_portfolios):
    weights = np.random.random(len(selected_stocks))
    weights /= np.sum(weights)

    portfolio_return = np.dot(weights, mean_returns)
    portfolio_volatility = np.sqrt(
        np.dot(weights.T, np.dot(cov_matrix, weights))
    )
    sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_volatility

    results.append([portfolio_return, portfolio_volatility, sharpe_ratio])
    weights_list.append(weights)

results_df = pd.DataFrame(
    results,
    columns=["Return", "Volatility", "Sharpe"]
)

weights_df = pd.DataFrame(
    weights_list,
    columns=selected_stocks
)

# -----------------------------
# Identify optimal portfolios
# -----------------------------
gmv_index = results_df["Volatility"].idxmin()
max_sharpe_index = results_df["Sharpe"].idxmax()

gmv_weights = weights_df.loc[gmv_index]
max_sharpe_weights = weights_df.loc[max_sharpe_index]

# -----------------------------
# Create comparison table
# -----------------------------
comparison = pd.DataFrame({
    "GMV_Weight": gmv_weights,
    "MaxSharpe_Weight": max_sharpe_weights
})

# Save table
comparison.to_csv("outputs/tables/portfolio_weights_comparison.csv")

print("Global Minimum Variance Portfolio:")
print(results_df.loc[gmv_index])
print("\nMaximum Sharpe Ratio Portfolio:")
print(results_df.loc[max_sharpe_index])

print("\nWeight comparison table saved to outputs/tables/")
