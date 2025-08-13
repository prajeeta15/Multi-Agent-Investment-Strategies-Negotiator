# run_mvp.py
import os
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta, time
import pytz
import matplotlib.pyplot as plt

# --- strategy imports (FUNCTION-BASED for mom & meanrev) ---
from strategies.momentum import momentum_agent            # returns pd.Series of weights
from strategies.mean_reversion import mean_reversion_agent  # returns pd.Series of weights
from strategies.options_hedge import OptionsHedgeAgent     # class-based StrategyAgent
from strategies.base import Proposal

# --- allocator (uses softmax_vote(proposals, corr_penalty, corr_row)) ---
from negotiation import allocator

# ===== Settings =====
TICKERS = ["AAPL", "MSFT", "GOOG"]
INTERVAL = "1m"
LOOKBACK_MINUTES = 50

# math params (keep in sync with your function-based agents)
MOM_LOOKBACK = 10
MR_LOOKBACK = 20
MR_ZTHRESH = 1.0
CORR_WIN = 30        # bars used to compute correlation penalty
CORR_PENALTY = 0.2   # strength of correlation penalty in allocator

# ===== Data =====
def fetch_realtime_data(tickers: List[str], interval: str = "1m", lookback_minutes: int = 50) -> Dict[str, pd.DataFrame]:
    """Fetch intraday data for today since open, limited by lookback window."""
    eastern = pytz.timezone("US/Eastern")
    now_est = datetime.now(eastern)
    market_open = eastern.localize(datetime.combine(now_est.date(), time(9, 30)))
    start_time = max(now_est - timedelta(minutes=lookback_minutes), market_open)

    dfs: Dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        df = yf.download(
            tickers=ticker,
            period="1d",
            interval=interval,
            progress=False
        )
        if df.empty:
            continue
        df = df.reset_index()
        if "Datetime" in df.columns:
            df.rename(columns={"Datetime": "Date", "Open":"open","High":"high","Low":"low","Close":"close","Volume":"volume"}, inplace=True)
        df["Date"] = pd.to_datetime(df["Date"]).dt.floor("T")
        df = df[df["Date"] >= start_time].copy()
        dfs[ticker] = df
    return dfs

def build_history_matrix_upto(market_data: Dict[str, pd.DataFrame], dt) -> pd.DataFrame:
    """Combine close prices up to dt into a single dataframe with Date index."""
    cols = {}
    for sym, df in market_data.items():
        dfh = df[df["Date"] <= dt]
        if dfh.empty:
            continue
        cols[sym] = dfh.set_index("Date")["close"]
    if not cols:
        return pd.DataFrame()
    px_df = pd.concat(cols.values(), axis=1, keys=cols.keys()).sort_index()
    return px_df

def corr_row_from_returns(px_hist: pd.DataFrame, win: int = 30) -> Dict[Tuple[str, str], float]:
    """Compute pairwise correlation dict from rolling returns."""
    if px_hist.shape[0] < 2:
        return {}
    rets = px_hist.pct_change().dropna()
    rets = rets.tail(win) if len(rets) > win else rets
    if rets.empty:
        return {}
    C = rets.corr().fillna(0.0)
    out: Dict[Tuple[str, str], float] = {}
    syms = list(C.columns)
    for i, a in enumerate(syms):
        for b in syms[i+1:]:
            out[(a, b)] = float(C.loc[a, b])
    return out

# ===== Utility to wrap weights into Proposal with rationale/utility =====
def momentum_proposal(px_hist: pd.DataFrame) -> Proposal:
    if px_hist.shape[0] < MOM_LOOKBACK + 1:
        return Proposal({}, 0.0, "Insufficient history for momentum.", [])
    # weights via your function-based agent
    w = momentum_agent(px_hist, lookback=MOM_LOOKBACK).fillna(0.0)
    # utility = sum of positive raw momentum scores (captures magnitude)
    curr = px_hist.iloc[-1]
    past = px_hist.iloc[-MOM_LOOKBACK]
    mom_scores = ((curr - past) / past).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    pos_scores = mom_scores.clip(lower=0)
    util = float(pos_scores.sum())
    # brief rationale/evidence
    tops = pos_scores.sort_values(ascending=False).head(3)
    ev = [f"{t}: M={tops[t]:.2%}" for t in tops.index if tops.get(t, 0) > 0]
    return Proposal(
        weights=w.to_dict(),
        utility=util,
        rationale=f"Momentum: allocate to positive M over {MOM_LOOKBACK} bars.",
        evidence=ev
    )

def meanrev_proposal(px_hist: pd.DataFrame) -> Proposal:
    if px_hist.shape[0] < MR_LOOKBACK + 1:
        return Proposal({}, 0.0, "Insufficient history for mean reversion.", [])
    # weights via your function-based agent
    w = mean_reversion_agent(px_hist, lookback=MR_LOOKBACK, z_threshold=MR_ZTHRESH).fillna(0.0)
    # compute z-scores at t for utility/evidence (same math as your agent)
    tail = px_hist.tail(MR_LOOKBACK)
    mu = tail.mean()
    sigma = tail.std().replace(0, np.nan)
    curr = px_hist.iloc[-1]
    z = ((curr - mu) / sigma).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    z_masked = z.where(z.abs() >= MR_ZTHRESH, 0.0)
    util = float(z_masked.abs().sum())
    # rationale/evidence
    tops = z_masked.abs().sort_values(ascending=False).head(3)
    ev = [f"{t}: z={np.sign(z_masked[t]) * tops[t]:+.2f}" for t in tops.index if tops.get(t, 0) > 0]
    return Proposal(
        weights=w.to_dict(),
        utility=util,
        rationale=f"Mean Reversion: trade -z where |z| ≥ {MR_ZTHRESH} over {MR_LOOKBACK} bars.",
        evidence=ev
    )

# ===== Main loop =====
def run_agents_with_data(market_data: Dict[str, pd.DataFrame]):
    results = []

    # unified timeline
    all_dates = sorted(set().union(*[set(df["Date"]) for df in market_data.values()])) if market_data else []

    hedge_agent = OptionsHedgeAgent()  # delta-based hedge

    for dt in all_dates:
        px_hist = build_history_matrix_upto(market_data, dt)
        if px_hist.empty or px_hist.shape[1] == 0:
            continue

        # Require enough lookback for both agents
        need = max(MOM_LOOKBACK + 1, MR_LOOKBACK + 1)
        if px_hist.shape[0] < need:
            continue

        # current price snapshot for hedge agent
        px_row = px_hist.iloc[-1].to_dict()

        # agent proposals (wrap function outputs)
        mom_p = momentum_proposal(px_hist)
        mr_p  = meanrev_proposal(px_hist)

        # pass combined exposure to hedge agent
        avg_exposure = {}
        for k in set(mom_p.weights) | set(mr_p.weights):
            avg_exposure[k] = 0.5 * mom_p.weights.get(k, 0.0) + 0.5 * mr_p.weights.get(k, 0.0)

        feats_row = {f"{k}_weight": v for k, v in avg_exposure.items()}
        # (optional) if you had per-ticker deltas, add f"{k}_delta" here; default is 1.0 in agent.

        hedge_p = hedge_agent.propose(dt, px_row, feats_row)

        # correlation penalty inputs
        corr_row = corr_row_from_returns(px_hist, win=CORR_WIN)

        # negotiate
        proposals = [mom_p, mr_p, hedge_p]
        weights, scores = allocator.softmax_vote(proposals, corr_penalty=CORR_PENALTY, corr_row=corr_row)

        results.append({
            "Date": dt,
            "Weights": weights,
            "Scores": scores
        })

    return results

# ===== Save & Plot =====
def save_results(results: List[Dict]):
    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv("results/realtime_allocations.csv", index=False)
    print("\n=== Portfolio Allocation Results ===")
    print(df.to_string(index=False))

def plot_results(results):
    if not results:
        print("No results to plot.")
        return
    
    df = pd.DataFrame(results)
    os.makedirs("results", exist_ok=True)

    # Convert all keys to strings to avoid TypeError during sorting
    all_keys = sorted({str(k) for w in df["Weights"] for k in w.keys()})

    # --- Plot portfolio allocation over time ---
    plt.figure(figsize=(10, 6))
    for k in all_keys:
        series = [w.get(k, 0.0) for w in df["Weights"]]
        plt.plot(df["Date"], series, label=k)
    plt.xlabel("Time")
    plt.ylabel("Portfolio Weight")
    plt.title("Real-Time Portfolio Allocation")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("results/realtime_allocation_plot.png")
    plt.title("Portfolio Allocation Over Time")
    plt.ylabel("Weight")
    plt.xlabel("Date")
    plt.tight_layout()
    plt.savefig("results/stacked_allocation.png")

    plt.close()

    # --- Create a weights table ---
    weights_table = pd.DataFrame(
        [{str(k): w.get(k, 0.0) for k in all_keys} for w in df["Weights"]],
        index=df["Date"]
    )
    weights_table.index.name = "Date"

    # Save as CSV
    csv_path = "results/portfolio_weights.csv"
    weights_table.to_csv(csv_path)

    # Save as image (table screenshot)
    fig, ax = plt.subplots(figsize=(12, len(weights_table) * 0.3 + 1))
    ax.axis('off')
    tbl = ax.table(
        cellText=weights_table.round(4).reset_index().values,
        colLabels=weights_table.reset_index().columns,
        cellLoc='center',
        loc='center'
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.2)
    plt.savefig("plots/portfolio_weights_table.png", bbox_inches='tight')
    plt.close()

    import seaborn as sns
    fig, ax = plt.subplots(figsize=(12, len(weights_table)*0.3 + 1))
    sns.heatmap(weights_table, annot=True, fmt=".4f", cmap="RdYlGn", cbar=True, ax=ax)
    plt.savefig("results/portfolio_weights_heatmap.png", bbox_inches='tight')


    print(f"✅ tables saved in 'results/'\nCSV: {csv_path}")

# ===== Main =====
if __name__ == "__main__":
    print("Fetching real-time market data...")
    market_data = fetch_realtime_data(TICKERS, INTERVAL, LOOKBACK_MINUTES)
    if not market_data:
        print("No market data fetched — market might be closed.")
        raise SystemExit(0)

    print("Running multi-agent negotiation...")
    results = run_agents_with_data(market_data)

    save_results(results)
    plot_results(results)

    # Optional: your eval step (kept as-is if present in your project)
    try:
        from eval import ragas_eval  # import here to keep this file runnable without eval module
        print("\nEvaluating with RAGAS (if applicable)...")
        ragas_eval(results)
    except Exception as e:
        print("RAGAS evaluation skipped:", e)
