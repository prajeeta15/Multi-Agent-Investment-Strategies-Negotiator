import pandas as pd
import numpy as np

def momentum_agent(prices: pd.DataFrame, lookback: int = 10) -> pd.Series:
  
    """ If price has risen over the last `lookback` periods, expect it to keep rising (trend-following).
        If price has fallen, expect it to keep falling.
    
    Math:
        M(t) = (P(t) - P(t - n)) / P(t - n)
        Only positive momentum gets capital allocation.
    """

    # Step 1: Current price (P(t))
    current_price = prices.iloc[-1]

    # Step 2: Price n periods ago (P(t - n))
    past_price = prices.iloc[-lookback]

    # Step 3: Calculate momentum score for each asset
    # Formula: M(t) = (P(t) - P(t - n)) / P(t - n)
    momentum_score = (current_price - past_price) / past_price

    # Step 4: Keep only positive momentum (trend-following)
    positive_momentum = momentum_score.clip(lower=0)

    # Step 5: Normalize weights so they sum to 1
    if positive_momentum.sum() > 0:
        weights = positive_momentum / positive_momentum.sum()
    else:
        # No asset has positive momentum → no allocation
        weights = pd.Series(0, index=prices.columns)

    return weights
