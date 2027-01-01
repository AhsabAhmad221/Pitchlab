"""Offline tests: run before every build so a bad change never reaches the site.

    pip install pytest && pytest -q
"""
import json
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from pipeline import backtest, build, config as C, elo, ledger, markets, ratings, sources, styles
from pipeline.names import build_map, match_name
from pipeline.players import PlayerModel


# --------------------------------------------------------------- fixtures
def synthetic_league(league_id=39, seasons=(2024, 2025, 2026), seed=1, upto="2026-11-01"):
    """Three seasons of double round-robin with known team strengths."""
    rng = np.random.default_rng(seed)
    teams = [f"Team{i:02d}" for i in range(20)]
    att = np.linspace(0.45, -0.45, 20)          # Team00 strongest
    rows = []
    for s in seasons:
        day = pd.Timestamp(f"{s}-08-15 14:00", tz="UTC")
        pairs = [(h, a) for h in range(20) for a in range(20) if h != a]
        rng.shuffle(pairs)
        for k, (h, a) in enumerate(pairs):
            ko = day + pd.Timedelta(days=7 * (k // 10))
            lh = np.exp(0.15 + 0.25 + att[h] + att[a] * -1)
            la = np.exp(0.15 + att[a] - att[h])
            hc, ac = rng.poisson(5.5 + 2 * att[h]), rng.poisson(4.5 + 2 * att[a])
            rows.append({"league_id": league_id, "season": sources.season_code(s), "kickoff": ko,
                         "home": teams[h], "away": teams[a],
                         "hg": rng.poisson(lh), "ag": rng.poisson(la),
                         "hs": rng.poisson(13), "as_": rng.poisson(11), "hst": rng.poisson(4.5),
                         "ast": rng.poisson(3.8), "hf": rng.poisson(11), "af": rng.poisson(11.5),
                         "hc": hc, "ac": ac, "hy": rng.poisson(1.8), "ay": rng.poisson(2.1),
                         "hr": 0, "ar": 0, "referee": f"Ref{rng.integers(12)}"})
    df = pd.DataFrame(rows).sort_values("kickoff").reset_index(drop=True)
    df["hst"] = np.minimum(df["hst"], df["hs"])
    df["ast"] = np.minimum(df["ast"], df["as_"])
    df.loc[df["kickoff"] >= pd.Timestamp(upto, tz="UTC"), ["hg", "ag"]] = np.nan
    return df


# ------------------------------------------------------------------ names
@pytest.mark.parametrize("raw,expected", [
    ("Manchester United FC", "Man United"), ("Manchester City FC", "Man City"),
    ("Club Atlético de Madrid", "Ath Madrid"), ("Real Madrid CF", "Real Madrid"),
    ("RCD Espanyol de Barcelona", "Espanol"), ("FC Barcelona", "Barcelona"),
    ("Deportivo Alavés", "Alaves"), ("Paris Saint-Germain FC", "Paris SG"),
    ("Paris FC", "Paris FC"), ("FC Internazionale Milano", "Inter"), ("AC Milan", "Milan"),
    ("Borussia Mönchengladbach", "M'gladbach"), ("1. FC Köln", "FC Koln"),
    ("Spurs", "Tottenham"), ("Man Utd", "Man United"), ("Nott'm Forest", "Nott'm Forest"),
])
def test_name_mapping(raw, expected):
    cands = ["Man United", "Man City", "Ath Madrid", "Real Madrid", "Espanol", "Barcelona",
             "Alaves", "La Coruna", "Paris SG", "Paris FC", "Inter", "Milan", "M'gladbach",
             "Dortmund", "FC Koln", "Tottenham", "Nott'm Forest"]
    assert match_name(raw, cands) == expected


def test_unknown_name_is_left_out():
    mapping, missing = build_map(["Some Unknown Club"], ["Arsenal"])
    assert mapping == {} and missing == ["Some Unknown Club"]


# ------------------------------------------------------------------ model
def test_ratings_recover_strength_order():
    df = synthetic_league()
    now = pd.Timestamp("2026-11-01", tz="UTC")
    m = ratings.fit(df[df["hg"].notna()], "hg", "ag", now, dixon_coles=True)
    assert m.strength("Team00") > m.strength("Team10") > m.strength("Team19")
    assert m.home > 0                                   # home advantage is positive
    assert -0.2 <= m.rho <= 0.2


def test_prediction_is_a_valid_distribution():
    df = synthetic_league()
    lm = markets.fit_league(df[df["hg"].notna()], pd.Timestamp("2026-11-01", tz="UTC"))
    p = markets.predict(lm, "Team00", "Team19", "Ref1")
    o = p["outcome"]
    assert abs(o["home"] + o["draw"] + o["away"] - 1) < 1e-3
    assert o["home"] > o["away"]
    for v in (p["btts"], p["totals"]["over"], p["corners"]["over"], p["team_cards"]["over_3_5"]):
        assert 0 <= v <= 1
    assert p["corners"]["line"] % 1 == 0.5
    assert p["team_cards"]["referee_matches"] > 0
    unseen = markets.predict(lm, "Promoted FC", "Team00", None)   # never-seen team still works
    assert unseen["outcome"]["away"] > unseen["outcome"]["home"]


def test_score_matrix_sums_to_one():
    m = ratings.score_matrix(1.6, 1.1, -0.08)
    assert abs(m.sum() - 1) < 1e-9 and (m >= 0).all()


def test_backtest_beats_baseline_on_structured_data():
    df = synthetic_league()
    summary, preds = backtest.run(df, pd.Timestamp("2025-07-01", tz="UTC"),
                                  pd.Timestamp("2026-11-01", tz="UTC"))
    assert summary["n_matches"] > 300
    assert summary["skill_vs_baseline"] > 0
    assert summary["calibration_error"] < 0.08
    # walk-forward: no prediction may use a later block's data
    assert preds["kickoff"].is_monotonic_increasing


# ----------------------------------------------------------------- ledger
def test_ledger_lifecycle(tmp_path):
    led = {"entries": {}}
    ko = pd.Timestamp("2026-11-20 15:00", tz="UTC")
    fx = {"league_id": 39, "home": "A", "away": "B", "kickoff": ko.isoformat(),
          "outcome": {"home": 0.5, "draw": 0.3, "away": 0.2}}
    k = ledger.key(39, "2627", "A", "B")
    ledger.record(led, k, fx, ko - pd.Timedelta(days=2), "t")
    assert k in led["entries"]
    fx2 = {**fx, "outcome": {"home": 0.1, "draw": 0.1, "away": 0.8}}
    ledger.record(led, k, fx2, ko + pd.Timedelta(minutes=5), "t")   # after kickoff: frozen
    assert led["entries"][k]["outcome"]["home"] == 0.5
    late = ledger.key(39, "2627", "C", "D")
    ledger.record(led, late, {**fx, "home": "C", "away": "D"}, ko + pd.Timedelta(hours=1), "t")
    assert late not in led["entries"]                               # never logged after kickoff
    res = pd.DataFrame([{"league_id": 39, "home": "A", "away": "B", "hg": 2, "ag": 0, "kickoff": ko}])
    assert ledger.settle(led, res, lambda ts: "2627") == 1
    s = ledger.summary(led, 39)
    assert s["n"] == 1 and "calibration_error" not in s             # hidden below 50
    path = tmp_path / "l.json"
    ledger.save(path, led)
    assert ledger.load(path) == led


# ----------------------------------------------------------------- styles
def test_fdr_is_monotone_and_bounded():
    p = np.array([0.001, 0.02, 0.04, 0.3, 0.9])
    q = styles._bh(p)
    assert (q >= p).all() and (q <= 1).all()
    assert list(np.argsort(q)) == list(np.argsort(p))


# --------------------------------------------------------- full build, offline
def test_full_build_offline(tmp_path, monkeypatch):
    frames = {lg.id: synthetic_league(lg.id, seed=lg.id) for lg in C.LEAGUES}
    monkeypatch.setattr(sources, "load_results", lambda lg, seasons, mode: frames[lg.id])
    out = tmp_path / "public"
    data = build.build("mirror", "2026-11-01", out, tmp_path / "ledger.json", None)
    assert len(data["leagues"]) == 5 and data["fixtures"]
    for name in ["index.html", "data.json", "sw.js", "manifest.webmanifest", "404.html",
                 "robots.txt", "sitemap.xml", "og.png", "icons/icon-512.png",
                 "fonts/inter-latin-wght-normal.woff2"]:
        assert (out / name).exists(), name
    page = (out / "index.html").read_text()
    assert "__SITE_URL__" not in page and "/*__PITCHLAB_DATA__*/" not in page
    assert "fonts.googleapis.com" not in page                      # no third-party requests
    json.loads((out / "data.json").read_text())
    json.loads((out / "manifest.webmanifest").read_text())
    f = data["fixtures"][0]
    for key in ("match_id", "kickoff", "outcome", "expected_goals", "scorelines", "corners",
                "team_cards", "style_detail", "totals", "btts"):
        assert key in f, key

    # the page's JavaScript must at least parse
    if shutil.which("node"):
        scripts = re.findall(r"<script>(.*?)</script>", page, re.S)
        js = tmp_path / "page.js"
        js.write_text("\n".join(scripts))
        r = subprocess.run(["node", "--check", str(js)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


# ------------------------------------------------------------ model 3: blend and markets
def test_elo_uses_only_earlier_matches():
    df = synthetic_league()
    d = df[df["hg"].notna()].reset_index(drop=True)
    _, gaps = elo.run(d)
    changed = d.copy()
    changed.loc[200:, "hg"] = 9                                     # rewrite the future
    _, gaps2 = elo.run(changed)
    assert np.allclose(gaps[:201], gaps2[:201])                     # the past is unmoved
    ratings_, _ = elo.run(d)
    assert ratings_["Team00"] > ratings_["Team19"]


def test_fit_ignores_matches_after_as_of():
    df = synthetic_league(upto="2027-12-01")
    t = pd.Timestamp("2026-09-15", tz="UTC")
    a = markets.predict(markets.fit_league(df, t), "Team00", "Team10", "Ref1")
    b = markets.predict(markets.fit_league(df[df["kickoff"] < t], t), "Team00", "Team10", "Ref1")
    assert a == b


def test_scorelines_agree_with_outcome_and_missing_shots_is_fine():
    df = synthetic_league()
    now = pd.Timestamp("2026-11-01", tz="UTC")
    lm = markets.fit_league(df, now)
    p = markets.predict(lm, "Team00", "Team19", None)
    homes = sum(s["p"] for s in p["scorelines"] if s["home"] > s["away"])
    assert homes <= p["outcome"]["home"] + 1e-3
    bare = markets.fit_league(df.assign(hst=np.nan, ast=np.nan), now)
    assert bare.shots is None
    assert abs(sum(markets.predict(bare, "Team00", "Team19", None)["outcome"].values()) - 1) < 1e-3


def test_every_market_is_logged_and_scored():
    ko = pd.Timestamp("2027-01-10 15:00", tz="UTC")
    row = lambda pid, p, b: {"player_id": pid, "probability": p, "baseline": b}
    fx = {"league_id": 39, "home": "A", "away": "B", "kickoff": ko.isoformat(),
          "outcome": {"home": 0.5, "draw": 0.3, "away": 0.2},
          "totals": {"over": 0.6}, "btts": 0.55, "corners": {"line": 9.5, "over": 0.5},
          "team_cards": {"over_3_5": 0.6},
          "baseline": {"outcome": [0.44, 0.25, 0.31], "over25": 0.5, "btts": 0.5,
                       "corners": 0.5, "cards": 0.5},
          "has_players": True, "scorers": [row(1, 0.4, 0.2), row(2, 0.1, 0.2)],
          "assisters": [row(1, 0.2, 0.1)], "cards": [row(2, 0.3, 0.2)]}
    led, k = {"entries": {}}, ledger.key(39, "2627", "A", "B")
    ledger.record(led, k, fx, ko - pd.Timedelta(hours=3), "3.0.0")
    res = {"league_id": 39, "home": "A", "away": "B", "hg": 2, "ag": 1, "kickoff": ko,
           "hc": np.nan, "ac": np.nan, "hy": np.nan, "ay": np.nan, "hr": np.nan, "ar": np.nan}
    season = lambda ts: "2627"
    assert ledger.settle(led, pd.DataFrame([res]), season) == 1
    assert ledger.overall(led)["markets"]["corners"]["n"] == 0      # count not published yet
    full = {**res, "hc": 6, "ac": 3, "hy": 2, "ay": 2, "hr": 0, "ar": 0}
    assert ledger.settle(led, pd.DataFrame([full]), season) == 0    # filled in, not counted twice
    who = {("2627", "A", "B"): {"score": [1], "assist": [], "card": [2]}}
    assert ledger.settle_players(led, 39, who) == 1
    o = ledger.overall(led)
    assert (o["n"], o["correct"], o["home_wins"]) == (1, 1, 1)
    m = o["markets"]
    assert {x: m[x]["n"] for x in ledger.MARKETS} == {
        "over25": 1, "btts": 1, "corners": 1, "cards": 1, "score": 2, "assist": 1, "card": 1}
    assert m["over25"]["observed"] == 1 and m["corners"]["observed"] == 0 and m["cards"]["observed"] == 1
    assert m["score"]["skill_vs_baseline"] > 0 > m["assist"]["skill_vs_baseline"]


def test_player_model_settles_from_fpl_feed():
    el = lambda i, t, pos: {"id": i, "team": t, "element_type": pos, "minutes": 900, "starts": 10,
                            "expected_goals": "3.0", "expected_assists": "2.0", "yellow_cards": 2,
                            "status": "a", "web_name": f"P{i}", "first_name": "", "second_name": f"P{i}"}
    stat = lambda n, h, a: {"identifier": n, "h": [{"element": i, "value": 1} for i in h],
                            "a": [{"element": i, "value": 1} for i in a]}
    fx = {"team_h": 1, "team_a": 2, "finished": True, "kickoff_time": "2026-12-01T15:00:00Z",
          "stats": [stat("goals_scored", [1], []), stat("assists", [], [2]),
                    stat("yellow_cards", [1], []), stat("red_cards", [], [2])]}
    boot = {"teams": [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Chelsea"}],
            "elements": [el(1, 1, 4), el(2, 2, 3)], "_fixtures": [fx, {**fx, "finished": False}]}
    pm = PlayerModel(boot, ["Arsenal", "Chelsea"])
    assert pm.results(build.season_of) == {
        ("2627", "Arsenal", "Chelsea"): {"score": [1], "assist": [2], "card": [1, 2]}}
    f = pm.fixture("Arsenal", "Chelsea", {"expected_goals": {"home": 1.5, "away": 1.0},
                                          "team_cards": {"expected_home": 2, "expected_away": 2}})
    for rows in (f["scorers"], f["assisters"], f["cards"]):
        assert rows and all(0 < r["baseline"] < 1 for r in rows)
