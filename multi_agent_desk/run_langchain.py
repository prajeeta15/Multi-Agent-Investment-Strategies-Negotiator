# run_langchain.py
from langgraph.graph import StateGraph, END
from typing import TypedDict, List
from strategies.base import Proposal
from strategies.momentum import MomentumAgent
from strategies.mean_reversion import MeanRevAgent
from strategies.options_hedge import OptionsHedgeAgent
from negotiation.allocator import softmax_vote
from tools.market import load_prices, add_features

class DeskState(TypedDict):
    date: object
    px_row: object
    feats_row: object
    proposals: List[Proposal]
    final_weights: dict
    rationales_log: list

def agent_node(agent):
    def _node(state: DeskState):
        p = agent.propose(state["date"], state["px_row"], state["feats_row"], history=None)
        return {"proposals": state.get("proposals", []) + [p],
                "rationales_log": state.get("rationales_log", []) + [{
                    "question": f"Why this allocation on {state['date'].date()}?",
                    "answer": p.rationale, "contexts": p.evidence
                }]}
    return _node

def allocator_node(state: DeskState):
    weights, _ = softmax_vote(state["proposals"], corr_penalty=0.2, corr_row={})
    return {"final_weights": weights}

def build_graph(agents):
    g = StateGraph(DeskState)
    for i,ag in enumerate(agents):
        g.add_node(f"agent_{i}", agent_node(ag))
    g.add_node("allocator", allocator_node)
    # chain agents sequentially → allocator
    start = f"agent_0"
    g.set_entry_point(start)
    for i in range(len(agents)-1):
        g.add_edge(f"agent_{i}", f"agent_{i+1}")
    g.add_edge(f"agent_{len(agents)-1}", "allocator")
    g.add_edge("allocator", END)
    return g.compile()

if __name__ == "__main__":
    px = load_prices(["AAPL","MSFT","GOOGL","AMZN","META","NVDA","SPY"], start="2020-01-01")
    rets, feats = add_features(px)
    agents = [MomentumAgent(), MeanRevAgent(), OptionsHedgeAgent()]
    app = build_graph(agents)

    weights_hist=[]
    for dt in feats.index:
        out = app.invoke({"date": dt, "px_row": px.loc[dt], "feats_row": feats.loc[dt],
                          "proposals": [], "final_weights": {}, "rationales_log": []})
        rec = {**{k:v for k,v in out["final_weights"].items() if not k.startswith("HEDGE_")},
               "HEDGE_PUT_SPY": out["final_weights"].get("HEDGE_PUT_SPY",0.0)}
        rec["date"]=dt
        weights_hist.append(rec)
    # …then run backtest and ragas as before
