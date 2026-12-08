"""Step 6: per-game predictions for one week (past or upcoming).

    python scripts/06_predict.py --week 14                # current season
    python scripts/06_predict.py --week 10 --refresh      # pull latest scores/lines/QBs first
    python scripts/06_predict.py --season 2025 --week 3   # any past week

Uses the final-report model by default (discrete score head, 5-seed ensemble, final features,
trained on 2006-2020 with early stopping on 2021-22); --model midterm uses the midterm
bivariate-normal MLP. Writes results/predictions_<season>_wk<week>.csv.
"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
import argparse
import numpy as np
import pandas as pd
from nflmodel.data import refresh_current_season
from nflmodel.features import build_features
from nflmodel.models import load_games, split, fit_mlp, predict_mlp, ALL_FEATURES, FINAL_FEATURES
from nflmodel.final_models import fit_ensemble, predict_ensemble, summarize_joint
from nflmodel.paths import RESULTS

ALPHA = 0.15
HP = dict(h=64, wd=1e-2, drop=0.2)                                         # midterm model
HP_DISCRETE = dict(h=32, wd=1e-3, drop=0.5, smooth=0.1, halflife=None)     # final model


def spread_text(team_home, team_away, line):
    """nflverse spread_line = expected home margin (positive = home favored)."""
    if pd.isna(line):
        return "n/a"
    if line == 0:
        return "PK"
    return f"{team_home} -{line:g}" if line > 0 else f"{team_away} -{-line:g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--season", type=int, default=None, help="default: latest season")
    ap.add_argument("--refresh", action="store_true", help="re-download this season's data first (~1 min)")
    ap.add_argument("--model", choices=["final", "midterm"], default="final")
    args = ap.parse_args()

    if args.refresh:
        refresh_current_season()
        build_features(ALPHA)

    df = load_games(ALPHA)
    season = args.season or int(df.season.max())
    tr, dv, _, _ = split(df)
    games = df[(df.season == season) & (df.week == args.week)].copy()
    if games.empty:
        sys.exit(f"No games found for {season} week {args.week}.")

    if args.model == "final":
        models = fit_ensemble(tr, dv, FINAL_FEATURES, **HP_DISCRETE)
        P = summarize_joint(predict_ensemble(models, games, FINAL_FEATURES), games)
    else:
        net, sc, _, _ = fit_mlp(tr, dv, seed=0, **HP)
        _, P = predict_mlp(net, sc, games, ALL_FEATURES, score=False)

    played = games.home_score.notna().values
    has_line = games.spread_line.notna().values
    has_total = games.total_line.notna().values
    pw, mm, tm, pc, po = (np.asarray(P[k], dtype=float) for k in ("pw", "mm", "tm", "pc", "po"))

    rows = []
    for i, g in enumerate(games.itertuples()):
        pick = g.home if pw[i] > 0.5 else g.away
        r = {
            "game": f"{g.away} @ {g.home}",
            "QBs": f"{g.away_qb} / {g.home_qb}" if pd.notna(g.home_qb) else "not listed",
            "pick": pick,
            "P(home win)": round(pw[i], 3),
            "pred margin (home)": round(mm[i], 1),
            "Vegas spread": spread_text(g.home, g.away, g.spread_line),
            "ATS pick": "" if not has_line[i] else (g.home if pc[i] > 0.5 else g.away),
            "P(home cover)": None if not has_line[i] else round(pc[i], 3),
            "pred total": round(tm[i], 1),
            "Vegas total": g.total_line,
            "O/U pick": "" if not has_total[i] else ("over" if po[i] > 0.5 else "under"),
            "P(over)": None if not has_total[i] else round(po[i], 3),
            "final": "" if not played[i] else f"{g.away} {g.away_score:.0f} - {g.home_score:.0f} {g.home}",
        }
        if played[i]:
            margin = g.home_score - g.away_score
            r["winner ok"] = "push" if margin == 0 else ("Y" if (pw[i] > 0.5) == (margin > 0) else "N")
            if has_line[i]:
                c = margin - g.spread_line
                r["ATS ok"] = "push" if c == 0 else ("Y" if (pc[i] > 0.5) == (c > 0) else "N")
            if has_total[i]:
                o = g.home_score + g.away_score - g.total_line
                r["O/U ok"] = "push" if o == 0 else ("Y" if (po[i] > 0.5) == (o > 0) else "N")
        rows.append(r)

    out = pd.DataFrame(rows)
    path = RESULTS / f"predictions_{season}_wk{args.week}.csv"
    out.to_csv(path, index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"\n{season} week {args.week}: {len(out)} games ({played.sum()} played)\n")
    print(out.drop(columns=["QBs"]).fillna("").to_string(index=False))
    if played.any():
        def rate(col):
            s = out.loc[out[col].isin(["Y", "N"]), col] if col in out else pd.Series(dtype=str)
            return f"{(s == 'Y').sum()}/{len(s)}" if len(s) else "n/a"
        print(f"\nPlayed games -- winner: {rate('winner ok')}, ATS: {rate('ATS ok')}, O/U: {rate('O/U ok')}")
    if (~played & ~has_line).any():
        print("\nNote: some games have no Vegas line or listed QBs yet; rerun with --refresh closer to kickoff.")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
