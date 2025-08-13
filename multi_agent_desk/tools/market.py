import pandas as pd
import numpy as np
import yfinance as yf

def load_prices(tickers, start="2018-01-01", end=None):
    """Load historical prices from yfinance and forward-fill missing data."""
    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    px = px.dropna(how="all").ffill()
    return px

def add_features(px: pd.DataFrame):
    """Compute momentum, z-score, volatility, and drawdown features."""
    rets = px.pct_change().fillna(0.0)
    feat_dict = {}

    for t in px.columns:
        feat_dict[f"{t}_mom_20"] = px[t].pct_change(20).fillna(0.0)
        feat_dict[f"{t}_zscore_5"] = ((px[t] - px[t].rolling(5).mean()) / 
                                      (px[t].rolling(5).std() + 1e-9)).fillna(0.0)
        feat_dict[f"{t}_vol_20"] = (rets[t].rolling(20).std() * np.sqrt(252)).fillna(0.0)
        feat_dict[f"{t}_drawdown"] = (px[t] / px[t].cummax() - 1.0).fillna(0.0)

    feat_df = pd.DataFrame(feat_dict, index=px.index)
    return rets, feat_df

def rolling_corr(rets: pd.DataFrame, lookback=60):
    """Compute simplified rolling correlations between all ticker pairs."""
    corr_dict = {}
    tickers = rets.columns
    for i, t1 in enumerate(tickers):
        for j, t2 in enumerate(tickers):
            if i < j:
                corr_name = f"{t1}_{t2}_corr"
                corr_dict[corr_name] = rets[t1].rolling(lookback).corr(rets[t2]).fillna(0.0)
    corr_df = pd.DataFrame(corr_dict, index=rets.index)
    return corr_df
