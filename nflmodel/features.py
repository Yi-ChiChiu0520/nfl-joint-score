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

# QB rating = shrunk, exponentially decayed EPA per dropback of the listed starting QB
QB_PRIOR = -0.10   # replacement-level EPA/dropback assumed for a QB with little history
QB_K = 150         # prior weight, in dropbacks
QB_DECAY = 0.95    # weight multiplier on a QB's history each time he plays a game
INJ_GROUPS = {     # injury-report positions -> groups
    "ol": {"T", "G", "C", "OT", "OG", "OL"},
    "skill": {"WR", "TE", "RB", "FB", "HB"},
    "front": {"DE", "DT", "NT", "DL", "LB", "OLB", "ILB", "MLB", "EDGE"},
    "secondary": {"CB", "S", "SS", "FS", "DB", "SAF"},
}
INJ_FIRST_SEASON = 2009


def _injury_table():
    """(season, week, team) -> counts of depth-chart starters listed Out/Doubtful (by group)
    and Questionable. Both come from reports published before the game."""
    inj = pd.read_parquet(RAW / "injuries.parquet")
    st = pd.read_parquet(RAW / "starters.parquet")
    # A starter is anyone listed first on the depth chart in this week or any of the 3 weeks before:
    # teams often update the chart for the injured player's replacement before the game.
    st = pd.concat([st.assign(week=st.week + k) for k in range(4)]).drop_duplicates()
    st["starter"] = 1
    inj = inj.merge(st, on=["season", "week", "team", "gsis_id"], how="left")
    inj = inj[inj.starter == 1]
    out = inj[inj.report_status.isin(["Out", "Doubtful"])]
    q = inj[inj.report_status == "Questionable"]
    rows = {}
    for (se, wk, tm), grp in out.groupby(["season", "week", "team"]):
        d = {f"out_{g}": int(grp.position.isin(pos).sum()) for g, pos in INJ_GROUPS.items()}
        d["out_qb"] = int((grp.position == "QB").sum())
        rows[(se, wk, tm)] = d
    for (se, wk, tm), grp in q.groupby(["season", "week", "team"]):
        rows.setdefault((se, wk, tm), {})["questionable"] = len(grp)
    return rows


INJ_KEYS = ["out_qb", "out_ol", "out_skill", "out_front", "out_secondary", "questionable"]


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
    qbg = pd.read_parquet(RAW / "qb_games.parquet")
    qb_by_game = {k: list(zip(v.passer_id, v.dropbacks, v.epa_sum)) for k, v in qbg.groupby(["game_id", "posteam"])}
    injuries = _injury_table()
    last_reg_week = s[s.game_type == "REG"].groupby("season").week.max().to_dict()

    state, elo, lastqb, lastseason, ngames = {}, {}, {}, {}, {}
    wins = {}                  # team -> wins this season (ties count 0.5)
    qb_s, qb_n, qb_c = {}, {}, {}   # passer -> decayed EPA sum, decayed dropbacks, career dropbacks

    def qb_rating(pid):
        return (qb_s.get(pid, 0.0) + QB_K * QB_PRIOR) / (qb_n.get(pid, 0.0) + QB_K)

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
        if lastseason.get(t) != season:
            wins[t] = 0.0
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
            # season context: playoff game, final regular-season week, win% so far (0.5 prior of 2 games)
            "playoff": int(g.game_type != "REG"),
            "final_week": int(g.game_type == "REG" and g.week == last_reg_week.get(g.season)),
            "h_winpct": (wins[h] + 1) / (ngames[h] + 2), "a_winpct": (wins[a] + 1) / (ngames[a] + 2),
            "inj_avail": int(g.season >= INJ_FIRST_SEASON),
        }
        for side, team, qid in (("h", h, g.home_qb_id), ("a", a, g.away_qb_id)):
            pid = qid if pd.notna(qid) else lastqb.get(team)       # no listed starter yet: assume last one
            r[f"{side}_qb_rating"] = qb_rating(pid)
            r[f"{side}_qb_exp"] = np.log1p(qb_c.get(pid, 0.0))
            inj = injuries.get((g.season, g.week, team), {})
            for k in INJ_KEYS:
                r[f"{side}_{k}"] = inj.get(k, 0)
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
            wins[t] += 1.0 if pf > pa else 0.5 if pf == pa else 0.0
            for pid, db, epa_sum in qb_by_game.get((g.game_id, t), []):   # every passer who dropped back
                qb_s[pid] = QB_DECAY * qb_s.get(pid, 0.0) + epa_sum
                qb_n[pid] = QB_DECAY * qb_n.get(pid, 0.0) + db
                qb_c[pid] = qb_c.get(pid, 0.0) + db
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
