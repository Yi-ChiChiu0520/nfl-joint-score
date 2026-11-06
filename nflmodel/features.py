"""Leak-free pre-kickoff features.

Games are processed in date order. Each game's row is written from the current
team state *before* that game's result is used to update the state, so a game's
features depend only on earlier games (checked by tests/test_leakage.py).
"""
import numpy as np
import pandas as pd
from .paths import RAW, PROCESSED

REG = 0.6  # keep 60% of each team's deviation from the league mean across seasons
LEAGUE = {"epa": 0.0, "sr": 0.44, "pass_epa": 0.05, "rush_epa": -0.08, "pf": 21.5}


def build_features(alpha=0.15, cutoff=None, save=True):
    """alpha = EWMA weight on the newest game. cutoff = 'YYYY-MM-DD' drops later games."""
    s = pd.read_parquet(RAW / "schedules.parquet")
    tg = pd.read_parquet(RAW / "team_games.parquet")
    s = s[s.home_score.notna() | (s.season == s.season.max())].copy()  # keep unplayed games of current season
    s["gameday"] = pd.to_datetime(s.gameday)
    if cutoff:
        s = s[s.gameday <= cutoff]
    s = s.sort_values(["gameday", "game_id"]).reset_index(drop=True)
    off = tg.set_index(["game_id", "posteam"])

    state, elo, lastqb, lastseason, ngames = {}, {}, {}, {}, {}

    def init(t, season):
        if t not in state:
            state[t] = {**{"o_" + k: v for k, v in LEAGUE.items()}, **{"d_" + k: v for k, v in LEAGUE.items()}}
            elo[t] = 1500.0
            ngames[t] = 0
        elif lastseason.get(t) != season:  # new season: shrink toward the league mean
            for k, v in LEAGUE.items():
                for side in ("o_", "d_"):
                    state[t][side + k] = v + REG * (state[t][side + k] - v)
            elo[t] = 1505 + (elo[t] - 1505) * 2 / 3
            ngames[t] = 0
        lastseason[t] = season

    rows = []
    for g in s.itertuples():
        h, a = g.home_team, g.away_team
        init(h, g.season)
        init(a, g.season)
        neutral = g.location == "Neutral"
        hfa = 0 if neutral else (48 if g.season < 2020 else 30)
        r = {
            "game_id": g.game_id, "season": g.season, "week": g.week, "game_type": g.game_type,
            "home": h, "away": a, "home_score": g.home_score, "away_score": g.away_score,
            "spread_line": g.spread_line, "total_line": g.total_line,
            "elo_diff": elo[h] - elo[a] + hfa, "neutral": int(neutral),
            "rest_diff": (g.home_rest or 7) - (g.away_rest or 7), "div_game": g.div_game,
            "dome": int(g.roof in ("dome", "closed")),
            "wind": 0 if pd.isna(g.wind) else g.wind, "temp": 70 if pd.isna(g.temp) else g.temp,
            # QB ids are missing for games too far ahead to have a listed starter: treat as "no change"
            "h_qb_change": int(lastqb.get(h) is not None and pd.notna(g.home_qb_id) and lastqb[h] != g.home_qb_id),
            "a_qb_change": int(lastqb.get(a) is not None and pd.notna(g.away_qb_id) and lastqb[a] != g.away_qb_id),
            "h_games": ngames[h], "a_games": ngames[a],
            "home_qb": g.home_qb_name, "away_qb": g.away_qb_name,
        }
        for k in state[h]:
            r["h_" + k] = state[h][k]
            r["a_" + k] = state[a][k]
        rows.append(r)
        if pd.isna(g.home_score):
            continue  # unplayed game: nothing to update

        # ---- update team state with this game's result ----
        for t, o, pf, pa in ((h, a, g.home_score, g.away_score), (a, h, g.away_score, g.home_score)):
            new, newd = {"pf": pf}, {"pf": pa}
            if (g.game_id, t) in off.index:
                x = off.loc[(g.game_id, t)]
                new.update(epa=x.epa, sr=x.sr, pass_epa=x.pass_epa, rush_epa=x.rush_epa)
            if (g.game_id, o) in off.index:  # what the opponent's offense did = this team's defense
                x = off.loc[(g.game_id, o)]
                newd.update(epa=x.epa, sr=x.sr, pass_epa=x.pass_epa, rush_epa=x.rush_epa)
            for k, v in new.items():
                if not pd.isna(v):
                    state[t]["o_" + k] = (1 - alpha) * state[t]["o_" + k] + alpha * v
            for k, v in newd.items():
                if not pd.isna(v):
                    state[t]["d_" + k] = (1 - alpha) * state[t]["d_" + k] + alpha * v
            ngames[t] += 1
        lastqb[h], lastqb[a] = g.home_qb_id, g.away_qb_id

        # ---- Elo update (FiveThirtyEight style) ----
        mov = g.home_score - g.away_score
        dr = elo[h] - elo[a] + hfa
        exp = 1 / (1 + 10 ** (-dr / 400))
        res = 1 if mov > 0 else 0 if mov < 0 else 0.5
        mult = np.log(abs(mov) + 1) * 2.2 / ((dr if mov > 0 else -dr) * 0.001 + 2.2)
        d = 20 * mult * (res - exp)
        elo[h] += d
        elo[a] -= d

    df = pd.DataFrame(rows)
    if save:
        df.to_parquet(feature_path(alpha))
    return df


def feature_path(alpha):
    return PROCESSED / f"games_alpha{alpha}.parquet"
