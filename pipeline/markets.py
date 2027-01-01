"""Turn fitted models into the per-fixture numbers the page shows."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

from . import config as C, elo, sources
from .ratings import TeamModel, fit, outcome, score_matrix


@dataclass
class LeagueModels:
    goals: TeamModel
    corners: TeamModel | None
    cards: TeamModel | None
    corner_phi: float
    card_phi: float
    referees: dict          # name -> (multiplier, matches)
    shots: TeamModel | None = None      # shots on target
    conversion: tuple = (0.0, 0.0)      # goals per shot on target, home and away
    elo: elo.EloModel | None = None
    base: dict | None = None            # league averages: what "no model" would say


def window_start(as_of: pd.Timestamp) -> pd.Timestamp:
    """First day of the seasons the rate models are fitted on."""
    return pd.Timestamp(f"{sources.season_start(as_of.date()) - C.FIT_SEASONS + 1}-07-01", tz="UTC")


def _base_rates(df: pd.DataFrame) -> dict:
    hg, ag = df["hg"], df["ag"]
    corners = (df["hc"] + df["ac"]).dropna()
    cards = (df["hy"] + df["ay"] + df["hr"].fillna(0) + df["ar"].fillna(0)).dropna()
    return {
        "outcome": [float((hg > ag).mean()), float((hg == ag).mean()), float((hg < ag).mean())],
        "over25": float((hg + ag > 2.5).mean()),
        "btts": float(((hg > 0) & (ag > 0)).mean()),
        "corners": corners.to_numpy(float), "cards": cards.to_numpy(float),
    }


def _dispersion(df, model: TeamModel, hcol, acol, as_of) -> float:
    d = df.dropna(subset=[hcol, acol])
    d = d[d["kickoff"] > as_of - pd.Timedelta(days=730)]
    if d.empty or model is None:
        return 1.0
    mu = np.array([sum(model.rates(h, a)) for h, a in zip(d["home"], d["away"])])
    y = (d[hcol] + d[acol]).to_numpy(float)
    return float(max(1.0, np.sum((y - mu) ** 2) / np.sum(mu)))


def _referees(df, cards: TeamModel | None, as_of) -> dict:
    if cards is None or "referee" not in df:
        return {}
    d = df.dropna(subset=["referee", "hy", "ay"])
    d = d[d["kickoff"] > as_of - pd.Timedelta(days=1100)]
    if d.empty:
        return {}
    exp = np.array([sum(cards.rates(h, a)) for h, a in zip(d["home"], d["away"])])
    obs = (d["hy"] + d["ay"] + d["hr"].fillna(0) + d["ar"].fillna(0)).to_numpy(float)
    k = 3.0 * exp.mean()                  # three matches' worth of shrinkage
    out = {}
    for ref, idx in d.groupby("referee").indices.items():
        out[ref] = ((obs[idx].sum() + k) / (exp[idx].sum() + k), len(idx))
    return out


def fit_league(df: pd.DataFrame, as_of: pd.Timestamp) -> LeagueModels | None:
    history = df[df["kickoff"] < as_of].dropna(subset=["hg", "ag"])
    since = window_start(as_of)
    df = history[history["kickoff"] >= since]
    goals = fit(df, "hg", "ag", as_of, dixon_coles=True)
    if goals is None:
        return None
    corners = fit(df, "hc", "ac", as_of)
    cd = df.assign(hcards=df["hy"] + df["hr"].fillna(0), acards=df["ay"] + df["ar"].fillna(0))
    cards = fit(cd, "hcards", "acards", as_of)
    sd = df.dropna(subset=["hst", "ast"])
    shots = fit(sd, "hst", "ast", as_of)
    conversion = (sd["hg"].sum() / max(sd["hst"].sum(), 1), sd["ag"].sum() / max(sd["ast"].sum(), 1))
    return LeagueModels(
        goals=goals, corners=corners, cards=cards,
        corner_phi=_dispersion(df, corners, "hc", "ac", as_of) if corners else 1.0,
        card_phi=_dispersion(cd, cards, "hcards", "acards", as_of) if cards else 1.0,
        referees=_referees(df, cards, as_of),
        shots=shots if min(conversion) > 0 else None, conversion=conversion,
        elo=elo.fit(history, since), base=_base_rates(df),
    )


def _over(line: float, mean: float, phi: float) -> float:
    k = math.floor(line)
    if phi <= 1.02:
        return float(poisson.sf(k, mean))
    n = mean / (phi - 1)
    return float(nbinom.sf(k, n, n / (n + mean)))


def expected_goals(lm: LeagueModels, home: str, away: str) -> tuple[float, float]:
    """Goals model blended (on the log scale) with shots on target x conversion."""
    lh, la = lm.goals.rates(home, away)
    if lm.shots:
        w = C.SOT_WEIGHT
        sh, sa = lm.shots.rates(home, away)
        lh = lh ** (1 - w) * (sh * lm.conversion[0]) ** w
        la = la ** (1 - w) * (sa * lm.conversion[1]) ** w
    return float(lh), float(la)


def _toward(base: float, p: float, keep: float) -> float:
    return base + keep * (p - base)


def predict(lm: LeagueModels, home: str, away: str, referee: str | None) -> dict:
    lh, la = expected_goals(lm, home, away)
    m = score_matrix(lh, la, lm.goals.rho)
    o = np.array(outcome(m))
    blended = (1 - C.ELO_WEIGHT) * o + C.ELO_WEIGHT * lm.elo.outcome(home, away) if lm.elo else o
    ph, pd_, pa = (float(x) for x in blended)
    g = np.arange(m.shape[0])
    over25 = _toward(lm.base["over25"], float(m[(g[:, None] + g[None, :]) > 2.5].sum()), C.OVER_KEEP)
    btts = _toward(lm.base["btts"], float(m[1:, 1:].sum()), C.BTTS_KEEP)
    # scorelines must agree with the blended home/draw/away numbers
    m = np.tril(m, -1) * ph / o[0] + np.diag(np.diag(m)) * pd_ / o[1] + np.triu(m, 1) * pa / o[2]
    flat = [(int(i), int(j), float(m[i, j])) for i in range(7) for j in range(7)]
    flat.sort(key=lambda x: -x[2])
    out = {
        "outcome": {"home": round(ph, 4), "draw": round(pd_, 4), "away": round(pa, 4)},
        "expected_goals": {"home": round(lh, 2), "away": round(la, 2)},
        "btts": round(btts, 4),
        "totals": {"over": round(over25, 4), "under": round(1 - over25, 4)},
        "scorelines": [{"home": i, "away": j, "p": round(p, 4)} for i, j, p in flat[:6]],
    }
    if lm.corners:
        ch, ca = lm.corners.rates(home, away)
        tot = ch + ca
        line = math.floor(tot) + 0.5 if tot - math.floor(tot) >= 0.5 else math.floor(tot) - 0.5
        line = max(line, 6.5)
        avg = float((lm.base["corners"] > line).mean())
        ov = _toward(avg, _over(line, tot, lm.corner_phi), C.CORNERS_KEEP)
        out["corners"] = {"line": line, "over": round(ov, 4), "under": round(1 - ov, 4),
                          "expected_home": round(ch, 2), "expected_away": round(ca, 2),
                          "expected_total": round(tot, 2)}
    else:
        out["corners"] = None
    if lm.cards:
        kh, ka = lm.cards.rates(home, away)
        mult, n = lm.referees.get(referee, (1.0, 0)) if referee else (1.0, 0)
        kh, ka = kh * mult, ka * mult
        tot = kh + ka
        out["team_cards"] = {
            "expected_home": round(kh, 2), "expected_away": round(ka, 2),
            "expected_total": round(tot, 2), "referee_multiplier": round(mult, 3),
            "referee_matches": int(n),
            **{f"over_{k}_5": round(_toward(float((lm.base["cards"] > k + 0.5).mean()),
                                            _over(k + 0.5, tot, lm.card_phi), C.CARDS_KEEP), 4)
               for k in (3, 4, 5)},
        }
    else:
        out["team_cards"] = None
    # what the league average alone would say: the yardstick every market is scored against
    b = lm.base
    out["baseline"] = {
        "outcome": [round(x, 4) for x in b["outcome"]],
        "over25": round(b["over25"], 4), "btts": round(b["btts"], 4),
        "corners": round(float((b["corners"] > out["corners"]["line"]).mean()), 4) if lm.corners else None,
        "cards": round(float((b["cards"] > 3.5).mean()), 4) if lm.cards else None,
    }
    return out


# ------------------------------------------------------------------- scoring
def forecast(pred: dict) -> dict:
    """The yes/no team markets as {name: {p, base[, line]}}, for the ledger and backtest."""
    b = pred["baseline"]
    out = {"over25": {"p": pred["totals"]["over"], "base": b["over25"]},
           "btts": {"p": pred["btts"], "base": b["btts"]}}
    if pred["corners"]:
        out["corners"] = {"p": pred["corners"]["over"], "base": b["corners"],
                          "line": pred["corners"]["line"]}
    if pred["team_cards"]:
        out["cards"] = {"p": pred["team_cards"]["over_3_5"], "base": b["cards"], "line": 3.5}
    return out


def happened(name: str, fc: dict, hg: int, ag: int, corners, cards) -> bool | None:
    """Did the market come in? None if the statistic is missing."""
    if name == "over25":
        return hg + ag > 2.5
    if name == "btts":
        return hg > 0 and ag > 0
    total = corners if name == "corners" else cards
    return None if total is None or pd.isna(total) else bool(total > fc["line"])


def score_binary(rows: list[tuple[float, float, bool]]) -> dict:
    """rows of (model probability, baseline probability, happened)."""
    if not rows:
        return {"n": 0}
    a = np.array(rows, float)
    hit = a[:, 2] == 1
    ll = [float(-np.log(np.clip(np.where(hit, a[:, i], 1 - a[:, i]), 1e-6, 1)).mean()) for i in (0, 1)]
    return {"n": len(a), "predicted": round(float(a[:, 0].mean()), 4),
            "observed": round(float(hit.mean()), 4), "log_loss": round(ll[0], 5),
            "baseline_log_loss": round(ll[1], 5),
            "skill_vs_baseline": round(1 - ll[0] / ll[1], 4)}
