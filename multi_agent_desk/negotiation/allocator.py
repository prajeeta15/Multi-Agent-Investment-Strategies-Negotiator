import numpy as np
from typing import List, Dict, Tuple, Any
from strategies.base import Proposal

def _to_float(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0

def _normalize(w: Dict[Any, Any]) -> Dict[Any, float]:
    clipped = {k: max(0.0, _to_float(v)) for k, v in w.items()}
    s = sum(clipped.values())
    if s > 0:
        return {k: v / s for k, v in clipped.items()}
    return {k: 0.0 for k in w.keys()}

def softmax_vote(
    proposals: List[Proposal],
    corr_penalty: float = 0.0,
    corr_row: Dict[Tuple[str, str], float] = None
):
    if not proposals:
        return {}, {}

    if corr_row is None:
        corr_row = {}

    scores: List[float] = []
    normalized_weights: List[Dict[Any, float]] = []

    # --- Score proposals ---
    for p in proposals:
        nw = _normalize(p.weights)
        normalized_weights.append(nw)

        assets = list(nw.keys())
        if corr_row and len(assets) > 1:
            pairs = [(a, b) for i, a in enumerate(assets) for b in assets[i + 1:]]
            avg_corr = np.mean([
                corr_row.get((a, b), corr_row.get((b, a), 0.0))
                for a, b in pairs
            ]) if pairs else 0.0
        else:
            avg_corr = 0.0

        score = _to_float(p.utility) - _to_float(corr_penalty) * avg_corr
        scores.append(score)

    # --- Softmax over scores ---
    scores_arr = np.array(scores, dtype=float)
    if scores_arr.size > 0:
        sm = np.exp(scores_arr - np.max(scores_arr))
        sm /= sm.sum() if sm.sum() > 0 else 1.0
    else:
        sm = np.array([1.0], dtype=float)

    # --- Blend proposals ---
    final: Dict[Any, float] = {}
    for a_idx, nw in enumerate(normalized_weights):
        for k, v in nw.items():
            final[k] = final.get(k, 0.0) + sm[a_idx] * _to_float(v)

    # --- Split core vs hedge ---
    pos = {k: v for k, v in final.items() if not (isinstance(k, str) and k.startswith("HEDGE_"))}
    hedge = {k: v for k, v in final.items() if (isinstance(k, str) and k.startswith("HEDGE_"))}

    # --- Normalize core positions ---
    s_pos = sum(_to_float(v) for v in pos.values())
    if s_pos > 0:
        pos = {k: _to_float(v) / s_pos for k, v in pos.items()}
    else:
        # Fallback: Equal allocation among cores if proposals gave zero
        if pos:
            equal_w = 1.0 / len(pos)
            pos = {k: equal_w for k in pos.keys()}

    return {**pos, **hedge}, dict(enumerate(_to_float(x) for x in scores))
