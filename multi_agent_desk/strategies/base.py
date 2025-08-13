from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional
from abc import ABC, abstractmethod
import math


@dataclass(frozen=True)
class Proposal:
    """
    Fields
            weights : Dict[str, float]
        Target weights for each ticker. Typically sum to 1.0 for long-only;
        may sum to 0.0 for market-neutral agents.
    utility : float
        Agent’s scalar utility score for this proposal (higher = better).
    rationale : str
        Short natural-language explanation of the proposal.
    evidence : List[str]
        Brief evidence notes (indicators, links, calculations).
    """
    weights: Dict[str, float]
    utility: float
    rationale: str = ""
    evidence: List[str] = field(default_factory=list)

    def tickers(self) -> List[str]:
        return list(self.weights.keys())

    def weight_sum(self) -> float:
        return float(sum(self.weights.values()))


class StrategyAgent(ABC):
    """
    Base class for all strategy agents.

    Subclasses must implement `propose(date, px_row, feats_row)` and may use
    `_sanitize_weights` to enforce constraints and normalization before
    packaging a `Proposal`.
    """
    name: str = "BaseAgent"

    @abstractmethod
    def propose(self, date, px_row: Mapping[str, float], feats_row: Mapping[str, float]) -> Proposal:
        """
        Generate a Proposal given current market snapshot.

        Args:
            date: Current timestamp (datetime or pd.Timestamp)
            px_row: Mapping of current prices {ticker: price}
            feats_row: Mapping of current features {feature_name: value}

        Returns:
            Proposal: Agent's proposed weights, utility, rationale, evidence.
        """
        raise NotImplementedError

    # ---------- Helper utilities for subclasses ----------

    def _sanitize_weights(
        self,
        weights: Mapping[str, float],
        *,
        long_only: bool = True,
        normalize: bool = True,
        drop_nans: bool = True,
        eps: float = 1e-12,
    ) -> Dict[str, float]:
        """
        Clean and (optionally) normalize raw weights.

        - drop NaNs/inf
        - clip negatives if long_only
        - normalize to sum==1 if normalize=True and sum>eps
        - if sum <= eps, return all zeros (preserve keys)

        Parameters
        ----------
        weights : Mapping[str, float]
            Raw weights per ticker.
        long_only : bool
            If True, negatives are clipped to 0.
        normalize : bool
            If True, rescale so the sum of weights is 1 (if possible).
        drop_nans : bool
            If True, treat NaN/inf as 0; else raise ValueError.
        eps : float
            Small threshold to guard division-by-zero.

        Returns
        -------
        Dict[str, float]
            Cleaned weights.
        """
        cleaned: Dict[str, float] = {}
        for k, v in weights.items():
            if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
                if drop_nans:
                    v = 0.0
                else:
                    raise ValueError(f"Weight for '{k}' is NaN/inf.")
            if long_only and v < 0:
                v = 0.0
            cleaned[k] = float(v)

        total = sum(cleaned.values())
        if normalize:
            if abs(total) > eps:
                cleaned = {k: (w / total) for k, w in cleaned.items()}
            else:
                # No meaningful allocation → return zeros, keep same keys
                cleaned = {k: 0.0 for k in cleaned.keys()}

        return cleaned

    def _build_proposal(
        self,
        weights: Mapping[str, float],
        utility: float,
        rationale: str = "",
        evidence: Optional[List[str]] = None,
        *,
        long_only: bool = True,
        normalize: bool = True,
    ) -> Proposal:
        """
        Convenience method to produce a Proposal with sanitized weights.
        """
        safe_weights = self._sanitize_weights(
            weights, long_only=long_only, normalize=normalize
        )
        return Proposal(
            weights=safe_weights,
            utility=float(utility),
            rationale=rationale or "",
            evidence=evidence or [],
        )
