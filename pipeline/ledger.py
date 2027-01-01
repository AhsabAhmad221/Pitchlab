"""The live ledger: every forecast is written before kickoff and scored after.

Each run overwrites a fixture's entry with its latest forecast for as long as
kickoff is still in the future, then freezes it. Once the result is in the
data the entry is settled. The file is committed back to the repository, so
the record builds up run after run and cannot be quietly edited after the fact
without it showing in the git history.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import markets
from .backtest import calibration_error

PLAYER_MARKETS = {"score": "scorers", "assist": "assisters", "card": "cards"}
MARKETS = ["over25", "btts", "corners", "cards", *PLAYER_MARKETS]


def key(league_id: int, season: str, home: str, away: str) -> str:
    return f"{league_id}|{season}|{home}|{away}"


def load(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"entries": {}}


def save(path: Path, led: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(led, indent=1, sort_keys=True))


def record(led: dict, k: str, fixture: dict, now: pd.Timestamp, model_version: str) -> None:
    kickoff = pd.Timestamp(fixture["kickoff"])
    e = led["entries"].get(k)
    if e and (e.get("result") or pd.Timestamp(e["kickoff"]) <= now):
        return                                  # frozen
    if kickoff <= now:
        return                                  # never log after kickoff
    entry = {
        "league_id": fixture["league_id"], "home": fixture["home"], "away": fixture["away"],
        "kickoff": fixture["kickoff"], "logged_at": now.isoformat(),
        "model_version": model_version, "outcome": fixture["outcome"], "result": None,
    }
    if fixture.get("baseline"):
        entry["outcome_base"] = fixture["baseline"]["outcome"]
        entry["markets"] = markets.forecast(fixture)
    if fixture.get("has_players"):
        # exactly the players shown on the page: id -> [model, average player in that position]
        entry["players"] = {m: {str(p["player_id"]): [p["probability"], p["baseline"]]
                                for p in fixture[src]} for m, src in PLAYER_MARKETS.items()}
    led["entries"][k] = entry


def settle(led: dict, results: pd.DataFrame, season_of) -> int:
    """Attach full-time scores. `results` has league_id, home, away, hg, ag, kickoff."""
    done = 0
    # an entry stays open until its score and, where forecast, its corner and card counts are in
    open_ = {k: e for k, e in led["entries"].items() if not e.get("result")
             or ("markets" in e and not {"corners", "cards"} <= e["result"].keys())}
    if not open_:
        return 0
    idx = {}
    for r in results.dropna(subset=["hg", "ag"]).itertuples():
        res = {"home": int(r.hg), "away": int(r.ag)}
        corners = getattr(r, "hc", np.nan) + getattr(r, "ac", np.nan)
        cards = getattr(r, "hy", np.nan) + getattr(r, "ay", np.nan)
        if not pd.isna(corners):
            res["corners"] = int(corners)
        if not pd.isna(cards):
            res["cards"] = int(cards + np.nan_to_num(r.hr) + np.nan_to_num(r.ar))
        idx[key(r.league_id, season_of(r.kickoff), r.home, r.away)] = res
    for k, e in open_.items():
        if k in idx:
            done += not e.get("result")
            e["result"] = idx[k] if "markets" in e else {s: idx[k][s] for s in ("home", "away")}
    return done


def settle_players(led: dict, league_id: int, results: dict) -> int:
    """Attach who scored, assisted and was booked. `results` is PlayerModel.results()."""
    done = 0
    for k, e in led["entries"].items():
        lid, season, home, away = k.split("|")
        if int(lid) == league_id and "players" in e and not e.get("player_result") \
                and (season, home, away) in results:
            e["player_result"] = results[(season, home, away)]
            done += 1
    return done


def market_summary(entries) -> dict:
    """Every non-result market, scored against its league- or position-average baseline."""
    rows: dict[str, list] = {m: [] for m in MARKETS}
    for e in entries:
        r = e.get("result")
        if r:
            for name, fc in e.get("markets", {}).items():
                hit = markets.happened(name, fc, r["home"], r["away"], r.get("corners"), r.get("cards"))
                if hit is not None:
                    rows[name].append((fc["p"], fc["base"], hit))
        if e.get("player_result"):
            for name, ps in e["players"].items():
                came_in = set(e["player_result"][name])
                rows[name] += [(p, b, int(pid) in came_in) for pid, (p, b) in ps.items()]
    return {m: markets.score_binary(v) for m, v in rows.items()}


def _hits(rows) -> dict:
    fav = [max(("home", "draw", "away"), key=lambda s: e["outcome"][s]) for e in rows]
    res = ["home" if e["result"]["home"] > e["result"]["away"] else
           "draw" if e["result"]["home"] == e["result"]["away"] else "away" for e in rows]
    return {"n": len(rows), "correct": sum(f == r for f, r in zip(fav, res)),
            "home_wins": sum(r == "home" for r in res)}


def overall(led: dict) -> dict:
    """All leagues together, in total and for each model version."""
    rows = [e for e in led["entries"].values() if e.get("result")]
    versions = sorted({e["model_version"] for e in rows})
    return {**_hits(rows), "markets": market_summary(led["entries"].values()),
            "versions": [{"version": v, **_hits([e for e in rows if e["model_version"] == v])}
                         for v in versions]}


def summary(led: dict, league_id: int) -> dict:
    rows = [e for e in led["entries"].values()
            if e["league_id"] == league_id and e.get("result")]
    if not rows:
        return {"n": 0, "note": "No settled predictions yet."}
    P = np.array([[e["outcome"]["home"], e["outcome"]["draw"], e["outcome"]["away"]] for e in rows])
    y = np.array([0 if e["result"]["home"] > e["result"]["away"]
                  else 1 if e["result"]["home"] == e["result"]["away"] else 2 for e in rows])
    ll = float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))))
    out = {"n": len(rows), "log_loss": round(ll, 3),
           "accuracy": round(float(np.mean(P.argmax(1) == y)), 3)}
    if len(rows) >= 50:              # too noisy to mean anything below this
        out["calibration_error"] = round(calibration_error(P, y), 3)
    return out
