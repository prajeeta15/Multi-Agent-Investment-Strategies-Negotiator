# strategies/options_hedge.py
from __future__ import annotations
from .base import StrategyAgent, Proposal
from tools.news import retrieve_news


class OptionsHedgeAgent(StrategyAgent):
    """
        Reduce downside risk by buying put options to offset portfolio delta exposure.

    Math:
        Δ_P = sum(w_i * Δ_i)   # portfolio delta
        Hedge target: Δ_target (e.g., 0 for neutral)
        Hedge size: Δ_hedge = Δ_target - Δ_P
        Number of puts to buy ≈ Δ_hedge / Δ_put

    This assumes:
        - feats_row contains per-ticker option delta estimates as '{TICKER}_delta'
        - Portfolio weights (px_row keys) represent current equity exposure.
    """
    name = "OptionsHedge"

    def __init__(self, delta_target: float = 0.0, put_delta: float = -0.5):
        
        self.delta_target = delta_target
        self.put_delta = put_delta

    def propose(self, date, px_row, feats_row):
        """
        Propose hedge allocation.
        """
        # Step 1: Get current equity weights and deltas from feats_row
        weights = {ticker: feats_row.get(f"{ticker}_weight", 0.0) for ticker in px_row.keys()}
        deltas = {ticker: feats_row.get(f"{ticker}_delta", 1.0) for ticker in px_row.keys()}

        # Step 2: Compute total portfolio delta
        # Δ_P = sum(w_i * Δ_i)
        portfolio_delta = sum(weights[t] * deltas[t] for t in weights)

        # Step 3: Determine required delta change
        # Δ_hedge = Δ_target - Δ_P
        delta_hedge_needed = self.delta_target - portfolio_delta

        hedge_weights = {}
        utility = 0.0
        rationale = "No hedge needed."
        evidence = []

        # Step 4: If delta exposure is large, buy puts
        if abs(delta_hedge_needed) > 0.05:  # small tolerance to avoid micro-adjustments
            # Number of put contracts (in delta terms)
            num_put_equiv = delta_hedge_needed / self.put_delta

            # Assume each put contract weight ~ 1% notional per equivalent delta
            hedge_allocation = num_put_equiv * 0.01

            # Create hedge weight (negative for puts cost)
            hedge_weights = {"HEDGE_PUT_INDEX": hedge_allocation}

            # Utility: magnitude of risk reduction
            utility = abs(delta_hedge_needed)

            # Gather market news for context
            evidence = retrieve_news("INDEX", date)

            rationale = (
                f"Portfolio delta={portfolio_delta:.2f}, target={self.delta_target:.2f}, "
                f"hedge_needed={delta_hedge_needed:.2f}. Buying puts with delta={self.put_delta} "
                f"to offset exposure."
            )

        return Proposal(
            weights=hedge_weights,
            utility=float(utility),
            rationale=rationale,
            evidence=evidence
        )
