import pandas as pd
import numpy as np

def mean_reversion_agent(prices: pd.DataFrame, lookback: int = 20, z_threshold: float = 1.0) -> pd.Series:
    """
        If price deviates too far from its mean, it will revert back.
        Buy when price is below mean (z < -threshold), sell when above (z > threshold).
    
    Math:
        z(t) = (P(t) - μ) / σ
        μ = moving average of last n prices
        σ = standard deviation of last n prices
        w = -z / sum(|z|)
    """

    current_price = prices.iloc[-1]
    mean_price = prices.tail(lookback).mean()
    std_price = prices.tail(lookback).std()
    # Formula: z(t) = (P(t) - μ) / σ
    z_scores = (current_price - mean_price) / std_price

    z_scores = z_scores.where(z_scores.abs() >= z_threshold, 0)

    # Convert z-scores to weights
    # w = -z / sum(|z|) → long if z < 0 (below mean), short if z > 0 (above mean)
    abs_sum = z_scores.abs().sum()
    if abs_sum > 0:
        weights = -z_scores / abs_sum
    else:
        # No significant deviation → no allocation
        weights = pd.Series(0, index=prices.columns)

    return weights
