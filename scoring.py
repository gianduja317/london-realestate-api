"""
scoring.py
Deterministic investment & risk scoring engine (0-100).

Methodology
-----------
1. Each metric is converted to a percentile rank (0-100) against the distribution
   of all London unit postcodes (postcode-level reference population).
   - Higher-is-better metrics (PTAL, EPC efficiency, CAGR) keep the raw percentile.
   - Lower-is-better metrics (crime, PM2.5, price dispersion) use 100 - percentile.
2. Metric percentiles are weight-averaged into five sub-scores.
3. Sub-scores are weight-averaged into a composite score (0-100).
   Missing components are excluded and the remaining weights are re-normalised.
4. The composite is ranked against the composite distribution of all London
   unit postcodes to produce a London-wide percentile.

The engine is fully deterministic: identical inputs always yield identical outputs
(no randomness, no external calls).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

SCORING_VERSION = "1.1.0"

# Sub-score components: (column, direction (+1 higher is better / -1 lower is better), weight)
# The IMD direction is inferred from the data (see detect_imd_direction).
SUBSCORE_SPEC: Dict[str, List[Tuple[str, int, float]]] = {
    "price_stability": [("cagr_5y_pct", +1, 0.6), ("price_iqr_ratio_3y", -1, 0.4)],
    "transport": [("ptal_mean", +1, 1.0)],
    "safety": [("crime_total_mean", -1, 0.6), ("burglary_mean", -1, 0.2), ("imd", 0, 0.2)],
    "environment": [("pm25_mean", -1, 1.0)],
    "energy_efficiency": [("epc_current_eff_mean", +1, 0.8), ("epc_potential_ab_share", +1, 0.2)],
}

SUBSCORE_WEIGHTS: Dict[str, float] = {
    "price_stability": 0.30,
    "transport": 0.20,
    "safety": 0.20,
    "environment": 0.15,
    "energy_efficiency": 0.15,
}

SUBSCORE_LABELS = {
    "price_stability": "Price Stability & Growth",
    "transport": "Public Transport Accessibility (PTAL)",
    "safety": "Crime & Deprivation Risk",
    "environment": "Air Quality (PM2.5)",
    "energy_efficiency": "Energy Efficiency (EPC)",
}


def _isnan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def detect_imd_direction(values: np.ndarray) -> Tuple[int, str]:
    """Infer whether the IMD column is a score, a rank or a decile.

    - Decile (integers 1-10): 10 = least deprived -> higher is better (+1)
    - Rank (max > 1000):      1 = most deprived   -> higher is better (+1)
    - Score (otherwise):      higher = more deprived -> lower is better (-1)
    Override with the environment variable IMD_HIGHER_IS_BETTER=true/false.
    """
    forced = os.getenv("IMD_HIGHER_IS_BETTER", "").strip().lower()
    if forced in ("true", "1", "yes"):
        return +1, "forced_higher_is_better"
    if forced in ("false", "0", "no"):
        return -1, "forced_lower_is_better"
    v = values[~np.isnan(values)]
    if v.size == 0:
        return -1, "absent"
    vmax = float(v.max())
    if vmax <= 10 and v.min() >= 1:
        return +1, "decile"
    if vmax > 1000:
        return +1, "rank"
    return -1, "score"


@dataclass
class _Ref:
    sorted_values: np.ndarray
    direction: int


class Scorer:
    """Scorer that uses postcode-level column arrays as the reference distribution."""

    def __init__(self, reference: Mapping[str, np.ndarray]):
        self.refs: Dict[str, _Ref] = {}
        self.imd_kind = "absent"
        for sub, comps in SUBSCORE_SPEC.items():
            for col, direction, _w in comps:
                if col not in reference:
                    continue
                arr = np.asarray(reference[col], dtype="float64")
                if col == "imd":
                    direction, self.imd_kind = detect_imd_direction(arr)
                vals = np.sort(arr[~np.isnan(arr)])
                if vals.size >= 10:  # disable metrics with too small a reference sample
                    self.refs[col] = _Ref(vals, direction)

        # London-wide composite distribution (for percentile ranking), vectorised
        overall_all = self._overall_vectorized(reference)
        self.overall_sorted = np.sort(overall_all[~np.isnan(overall_all)])

    # ---- percentile ranks ------------------------------------------------
    @staticmethod
    def _pct(sorted_vals: np.ndarray, x):
        """Mid-rank percentile (tie-aware). x may be a scalar or an array."""
        n = sorted_vals.size
        lo = np.searchsorted(sorted_vals, x, side="left")
        hi = np.searchsorted(sorted_vals, x, side="right")
        return (lo + hi) / 2.0 / n * 100.0

    def metric_score(self, col: str, value) -> Optional[float]:
        ref = self.refs.get(col)
        if ref is None or _isnan(value):
            return None
        p = float(self._pct(ref.sorted_values, float(value)))
        return p if ref.direction > 0 else 100.0 - p

    # ---- vectorised composite (reference distribution) -------------------
    def _overall_vectorized(self, reference: Mapping[str, np.ndarray]) -> np.ndarray:
        n = len(next(iter(reference.values())))
        num = np.zeros(n)
        den = np.zeros(n)
        for sub, comps in SUBSCORE_SPEC.items():
            s_num = np.zeros(n)
            s_den = np.zeros(n)
            for col, _d, w in comps:
                ref = self.refs.get(col)
                if ref is None:
                    continue
                x = np.asarray(reference[col], dtype="float64")
                ok = ~np.isnan(x)
                p = self._pct(ref.sorted_values, np.where(ok, x, 0.0))
                if ref.direction < 0:
                    p = 100.0 - p
                s_num += np.where(ok, p * w, 0.0)
                s_den += np.where(ok, w, 0.0)
            has = s_den > 0
            sub_score = np.where(has, s_num / np.where(has, s_den, 1.0), 0.0)
            wt = SUBSCORE_WEIGHTS[sub]
            num += np.where(has, sub_score * wt, 0.0)
            den += np.where(has, wt, 0.0)
        out = np.full(n, np.nan)
        ok = den > 0
        out[ok] = num[ok] / den[ok]
        return out

    # ---- single-record scoring -------------------------------------------
    def score(self, record: Mapping[str, object]) -> dict:
        sub_scores: Dict[str, Optional[float]] = {}
        components: Dict[str, Dict[str, Optional[float]]] = {}
        for sub, comps in SUBSCORE_SPEC.items():
            num = den = 0.0
            comp_out: Dict[str, Optional[float]] = {}
            for col, _d, w in comps:
                s = self.metric_score(col, record.get(col))
                comp_out[col] = None if s is None else round(s, 1)
                if s is not None:
                    num += s * w
                    den += w
            components[sub] = comp_out
            sub_scores[sub] = (num / den) if den > 0 else None

        num = den = 0.0
        used_weights = {}
        for sub, s in sub_scores.items():
            if s is not None:
                num += s * SUBSCORE_WEIGHTS[sub]
                den += SUBSCORE_WEIGHTS[sub]
                used_weights[sub] = SUBSCORE_WEIGHTS[sub]
        overall = (num / den) if den > 0 else None

        percentile = None
        if overall is not None and self.overall_sorted.size > 0:
            percentile = round(float(self._pct(self.overall_sorted, overall)), 1)

        coverage = round(den / sum(SUBSCORE_WEIGHTS.values()), 2)
        return {
            "total_score": None if overall is None else round(overall, 1),
            "grade": grade(overall),
            "london_percentile": percentile,
            "sub_scores": {
                k: {
                    "label": SUBSCORE_LABELS[k],
                    "score": None if v is None else round(v, 1),
                    "weight": SUBSCORE_WEIGHTS[k],
                    "components": components[k],
                }
                for k, v in sub_scores.items()
            },
            "data_coverage": coverage,  # 1.0 = all five sub-scores available
            "effective_weights": {
                k: round(v / den, 3) for k, v in used_weights.items()
            } if den > 0 else {},
        }

    def describe(self) -> dict:
        return {
            "version": SCORING_VERSION,
            "method": "Each metric is percentile-ranked against all London unit postcodes, "
                      "then weight-averaged into sub-scores and a composite score. "
                      "Missing components are excluded and weights re-normalised.",
            "subscore_weights": SUBSCORE_WEIGHTS,
            "subscore_components": {
                k: [{"metric": c, "direction": ("higher_is_better" if (self.refs.get(c).direction if c in self.refs else d) > 0
                                               else "lower_is_better"), "weight": w}
                    for c, d, w in v]
                for k, v in SUBSCORE_SPEC.items()
            },
            "imd_interpretation": self.imd_kind,
            "grade_bands": {"A": ">= 80", "B": ">= 65", "C": ">= 50", "D": ">= 35", "E": "< 35"},
            "active_metrics": sorted(self.refs.keys()),
            "reference_population": "All London unit postcodes (postcode-level aggregates)",
        }


def grade(score: Optional[float]) -> Optional[str]:
    if score is None:
        return None
    for cut, g in ((80, "A"), (65, "B"), (50, "C"), (35, "D")):
        if score >= cut:
            return g
    return "E"
