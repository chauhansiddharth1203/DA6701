import pandas as pd

returns = pd.read_excel("data/daily_returns.xlsx")
categories = pd.read_excel("data/stock_categories.xlsx")

print("Returns data shape:", returns.shape)
print("Categories data shape:", categories.shape)
