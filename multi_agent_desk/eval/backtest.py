# eval/backtest.py
import pandas as pd, numpy as np

def backtest(weights_ts: pd.DataFrame, rets: pd.DataFrame, hedge_cost_col="HEDGE_PUT_SPY"):
    # weights_ts: index=dates, columns=tickers + hedge col
    aligned = rets.reindex(weights_ts.index).fillna(0.0)
    common = [c for c in weights_ts.columns if c in aligned.columns]
    pnl = (weights_ts[common] * aligned[common]).sum(axis=1)
    if hedge_cost_col in weights_ts:
        # naive: subtract hedge premium immediately when weight<0 (premium spend)
        pnl += weights_ts[hedge_cost_col].fillna(0.0)  # negative = cost
    eq = (1+pnl).cumprod()
    ann_ret = (eq.iloc[-1])**(252/len(eq)) - 1 if len(eq)>0 else 0
    ann_vol = pnl.std()*np.sqrt(252)
    sharpe  = ann_ret / (ann_vol+1e-9)
    mdd = ((eq/eq.cummax())-1).min()
    return {"ann_ret":ann_ret, "ann_vol":ann_vol, "sharpe":sharpe, "max_dd":mdd}, pnl, eq

def attribution(weights_ts: pd.DataFrame, rets: pd.DataFrame):
    aligned = rets.reindex(weights_ts.index).fillna(0.0)
    common = [c for c in weights_ts.columns if c in aligned.columns]
    contrib = (weights_ts[common] * aligned[common])
    return contrib
