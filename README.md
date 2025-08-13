# Multi-Agent Investment Strategy Negotiator 
## What is this?
basically a multi - agent (strategy type) negotiation system where each strategy type is arguing which is the better allocation to proceed with.

## Core Idea: 
We imagine a trading desk at a hedge fund:
- each **agent** is a **strategy type** (Momentum, Mean-Reversion,Options Hedge,Base)
- all agents get the same market data and news data

### Now what each agent does is that:
- they analyse the data using their own model/rules
- proposes an allocation (weight of assets) and explains why this is better
- retrieves evidence from prices, indicators, news to back up that decision

## Negotiation Layer:
We now have multiple "opinions" or "negotiations"
**The conflict**: If momentum agent says "Buy AAPL" and mean-reversion says "Sell AAPL", who wins?
**Allocator**: negotiation logic- the final boss
- our MVP uses softmax voting based on each agent's utility (strength of conviction) and correlation penalty (avoid all-in bets on similar assets)
- we can replace this with **Nash Bargaining** or other multi-agent decision mechanisms

## Evaluation:
two types:
1. performance metrics -> from backtesting
- annualized return
- annulaized volatility
- sharpe value
- max drawdown

2. Rationale Grounding -> using RAGAS
- faithfulness - is the agent's explanation factually correct relative to evidence?
- content precision/recall - did they use the most relevant evidence? did they miss something?
- combined into a Grounded Alpha score (performance x grounding)

## RAG in Finance Context:
- in classical RAG - Retrieval Augmented Generation, we retrieve documents, generate an answer grounded in them.
- but here , "answer" is the agent's rationale for allocation, "documents" are retrieved indicators and news
- RAGAS ensures the AI's decision aligns with the data it saw

## Code walkthrough:
```tools/market.py ```
- fetches market prices and computes indicators
- load_prices():
   - uses yfinance.download() to get price data for tickers
   - adjusts prices - removes splits/dividends
   - cleans Nan values
- add_features() calculates :
   - returns - pct_change
   - momentum - 20day% change
   - z-score - 5 day mean reversion signal
   - volatility - 20day rolling std x root 252 for annualization
   - drawdown - price/max-to-date - 1
- rolling_corr()
   - rolling correlation matrix over lookback days for diversifaction penalty

```tools/news.py```
- stub fucntion that returns fake headlines for a symbol on a date
- in real version it connects to NewsAPI or Finnhub

```strategies/base.py```
- defines **proposal** dataclass:
  - weigths -> dict of asset allocations
  - utility -> no. representing confidence/strength of signal
  - rationale -> explanation in natural language
  - evidence -> list of retrieved data/news snippets
- defines **StrategyAgent** base class:
 - propose() - must be implemented by each strategy

```strategies/momentum.py```
- Logic:
  - Sort assets by 20-day momentum.
  - Pick top k_top if above thresh momentum.
  - Equal weight them.
  - Utility = average momentum value of picks.
  - Retrieve relevant news.

- Key calls:
   - feats_row[(t, "mom_20")] → get momentum for asset t.
   - sorted(..., reverse=True) → rank by strongest momentum.

```strategies/mean_reversion.py```
- Logic:
  - Find assets with Z-score below threshold (oversold).
  - Equal weight them.
  - Utility = more negative Z-score → higher utility.
  - Retrieve news.

```strategies/options_hedge.py```
- Logic:
   - Check if volatility > vol_thresh OR drawdown < dd_thresh.
   - If yes → propose hedge (buy protective put) as a small negative weight (-0.02 = cost).
   - Utility = magnitude of risk conditions.

```negotiation/allocator.py```
- _normalize
  - Ensure all weights sum to 1 (positive-only normalization).

- softmax_vote
  - Compute scores = utility − correlation penalty.
  - Softmax over scores → converts to “agent influence”.
  - Combine each agent’s normalized weights using softmax influence.- Separate hedges from positions (hedges don’t get normalized to 100%).
  - Return final merged weights.

```eval/backtest.py```
- backtest
  - Multiply daily returns × weights to get daily PnL.
  - Add hedge costs if applicable.
  - Compute:
    - Ann Ret = CAGR from equity curve.
    - Ann Vol = std dev × √252.
    - Sharpe = Ann Ret / Ann Vol.
    - Max Drawdown = worst equity drop.

- attribution
  - Shows which assets contributed most to PnL.

```eval/ragas_eval.py```
- Prepares RAGAS dataset:
   - question → "Why this allocation on {date}?"
   - answer → agent’s rationale.
   - contexts → agent’s retrieved evidence.
- Calls evaluate() with RAGAS metrics.

```run_mvp.py```
- Load prices + features.
- Create agents: Momentum, Mean Reversion, Options Hedge.
- Loop over each date:
   - Call propose() for each agent → get proposals.
   - Pass proposals to softmax_vote() → get final portfolio.
   - Save weights and rationales.
- Backtest final portfolio.
- Optionally run RAGAS evaluation on sampled rationales.

> data -> agents -> negotiation -> evaluation
