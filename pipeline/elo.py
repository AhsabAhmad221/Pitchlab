"""Elo ratings and the win/draw/loss probabilities they imply.

A second opinion on team strength: unlike the goals model, Elo only looks at
results and who they came against. An ordered logit turns the rating gap into
home/draw/away probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

START, HOME_EDGE, K = 1450.0, 60.0, 20.0


def run(df: pd.DataFrame) -> tuple[dict, np.ndarray]:
    """Play through matches in date order. Returns final ratings and each match's
    home-minus-away gap as it stood before kickoff."""
    ratings: dict[str, float] = {}
    gaps = np.empty(len(df))
    d = df.sort_values("kickoff", kind="stable")
    for i, r in enumerate(d.itertuples()):
        h, a = ratings.get(r.home, START), ratings.get(r.away, START)
        gaps[i] = h - a
        expected = 1 / (1 + 10 ** (-(h - a + HOME_EDGE) / 400))
        actual = 1.0 if r.hg > r.ag else 0.5 if r.hg == r.ag else 0.0
        step = K * (1 + np.log1p(abs(r.hg - r.ag)) / 1.5) * (actual - expected)
        ratings[r.home], ratings[r.away] = h + step, a - step
    return ratings, gaps


def _probs(p, x):
    away = 1 / (1 + np.exp(-(p[0] - p[2] * x)))
    not_home = 1 / (1 + np.exp(-(p[0] + np.exp(p[1]) - p[2] * x)))
    return np.column_stack([1 - not_home, not_home - away, away])


@dataclass
class EloModel:
    ratings: dict
    params: np.ndarray

    def outcome(self, home: str, away: str) -> np.ndarray:
        gap = self.ratings.get(home, START) - self.ratings.get(away, START)
        return _probs(self.params, np.array([gap / 400]))[0]


def fit(history: pd.DataFrame, since: pd.Timestamp) -> EloModel | None:
    """Rate every team over all of `history`; fit the probabilities on matches from `since`."""
    d = history.dropna(subset=["hg", "ag"]).sort_values("kickoff", kind="stable")
    ratings, gaps = run(d)
    use = (d["kickoff"] >= since).to_numpy()
    if use.sum() < 30:
        return None
    hg, ag = d["hg"].to_numpy()[use], d["ag"].to_numpy()[use]
    y = np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
    x = gaps[use] / 400
    n = np.arange(len(y))
    res = minimize(lambda p: -np.log(np.clip(_probs(p, x)[n, y], 1e-9, 1)).mean(),
                   [-0.8, 0.0, 1.5], method="Nelder-Mead")
    return EloModel(ratings, res.x)
