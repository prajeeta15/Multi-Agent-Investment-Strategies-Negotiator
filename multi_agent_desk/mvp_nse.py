# run_mvp.py — Real-time NSE data version using nsepython
import os
import pandas as pd
from datetime import datetime, timedelta
from nsepython import nsefetch

from strategies import momentum, mean_reversion
from eval import ragas_eval

# -------------------
# CONFIG
# -------------------
TICKERS = ["APOLLOMICRO"]   # NSE symbol without .NS
LOOKBACK_MINUTES = 50       # How far back to fetch in minutes

# Ensure results folder exists
os.makedirs("results", exist_ok=True)

# -------------------
# STEP 1: Fetch latest market data
# -------------------
def fetch_realtime_data(tickers, lookback_minutes=50):
    end_time = datetime.now()
    start_time = end_time - timedelta(minutes=lookback_minutes)
    dfs = {}

    for ticker in tickers:
        try:
            url = f"https://www.nseindia.com/api/chart-databyindex?index={ticker}&indicesType=equity"
            data = nsefetch(url)

            if not data or "grapthData" not in data:
                print(f"⚠ No data returned for {ticker}")
                continue

            # NSE returns [timestamp, price] pairs
            records = data["grapthData"]
            df = pd.DataFrame(records, columns=["timestamp", "close"])

            # Convert timestamp to datetime
            df["Date"] = pd.to_datetime(df["timestamp"], unit="ms")
            df = df.drop(columns=["timestamp"])

            # Filter for lookback window
            mask = (df["Date"] >= start_time) & (df["Date"] <= end_time)
            df = df.loc[mask]

            # Add dummy OHLC/Volume since API gives only close
            df["open"] = df["close"]
            df["high"] = df["close"]
            df["low"] = df["close"]
            df["volume"] = 0

            dfs[ticker] = df.reset_index(drop=True)

        except Exception as e:
            print(f"❌ Error fetching data for {ticker}: {e}")

    return dfs

# -------------------
# STEP 2: Run strategies
# -------------------
def run_agents_with_data(market_data):
    results = []

    # Find only dates common to all tickers
    date_sets = [set(df["Date"]) for df in market_data.values() if not df.empty]
    if not date_sets:
        return results
    common_dates = set.intersection(*date_sets)

    for date in sorted(common_dates):
        snapshot = {}
        for sym, df in market_data.items():
            row = df[df["Date"] == date]
            if not row.empty:
                snapshot[sym] = row.iloc[0].to_dict()

        px_row = {sym: snapshot[sym]["close"] for sym in snapshot if "close" in snapshot[sym]}

        if not px_row:
            continue

        proposals = [
            momentum.propose(date, px_row, snapshot),
            mean_reversion.propose(date, px_row, snapshot)
        ]
        results.append({"Date": date, "Proposals": proposals})

    return results

# -------------------
# STEP 3: Save results
# -------------------
def save_results(results):
    df = pd.DataFrame(results)
    print("\n=== Portfolio Allocation Results ===\n")
    print(df.to_string(index=False))
    df.to_csv("results/realtime_allocations.csv", index=False)

# -------------------
# MAIN
# -------------------
if __name__ == "__main__":
    print("📡 Fetching real-time NSE market data...")
    market_data = fetch_realtime_data(TICKERS, LOOKBACK_MINUTES)

    print("🤖 Running multi-agent strategies...")
    results = run_agents_with_data(market_data)

    if results:
        save_results(results)
    else:
        print("⚠ No results to save. Check if market is open or ticker is correct.")

    print("\n📊 Evaluating with RAGAS (if applicable)...")
    try:
        ragas_eval(results)
    except Exception as e:
        print("RAGAS evaluation skipped:", e)
