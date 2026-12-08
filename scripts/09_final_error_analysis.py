"""Step 9 (final report): manual error analysis of the final model on dev.
Writes results/final_error_sample.csv (40 random dev games the final model got wrong) and prints
summary statistics that are compared with the midterm error analysis, and the example games in
Table 5 of the final report."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from nflmodel.paths import RESULTS

if __name__ == "__main__":
    d = pd.read_parquet(RESULTS / "final_preds_dev.parquet")
    d = d[d.margin != 0].copy()
    y = d.margin > 0
    d["final_wrong"] = (d.pw > .5) != y
    d["midterm_wrong"] = (d.pw_midterm > .5) != y
    d["line_wrong"] = (d.spread_line > 0) != y
    d["qb_gap"] = d.h_qb_rating - d.a_qb_rating
    wrong = d[d.final_wrong]
    sample = wrong.sample(40, random_state=0)
    cols = ["season", "week", "home", "away", "home_qb", "away_qb", "h_qb_rating", "a_qb_rating",
            "home_score", "away_score", "mode_home", "mode_away", "mm", "spread_line", "pw", "line_wrong", "midterm_wrong"]
    sample[cols].round(3).to_csv(RESULTS / "final_error_sample.csv", index=False)
    pd.set_option("display.width", 250)
    print(sample[cols].round(2).to_string(index=False))

    n = len(sample)
    print(f"\nFinal model wrong on {len(wrong)} of {len(d)} non-tied dev games (midterm: {d.midterm_wrong.sum()})")
    print(f"Fixed midterm mistakes: {(d.midterm_wrong & ~d.final_wrong).sum()}, new mistakes: {(~d.midterm_wrong & d.final_wrong).sum()}")
    print(f"Sample: line also wrong {sample.line_wrong.sum()}/{n}; decided by <=7 {(sample.margin.abs() <= 7).sum()}/{n}; "
          f"midterm also wrong {sample.midterm_wrong.sum()}/{n}")
    print(f"Sample: a QB changed {((sample.h_qb_change + sample.a_qb_change) > 0).sum()}/{n}; final week {(sample.final_week == 1).sum()}/{n}; "
          f"|P(win)-0.5| < 0.1: {((sample.pw - .5).abs() < .1).sum()}/{n}")
    for lab, m in (("final regular week", d.final_week == 1), ("a QB changed", (d.h_qb_change + d.a_qb_change) > 0),
                   ("weeks 1-4", d.week <= 4), ("all", d.week > 0)):
        x = d[m]
        print(f"Dev accuracy, {lab} (n={len(x)}): final {1 - x.final_wrong.mean():.3f}, midterm {1 - x.midterm_wrong.mean():.3f}, "
              f"line {1 - x.line_wrong.mean():.3f}")
    # games where the model and the line disagree on the winner
    dis = d[(d.pw > .5) != (d.spread_line > 0)]
    print(f"Disagreements with the line: {len(dis)}; final right in {(~dis.final_wrong).sum()}")
    # QB rating of the listed starter in mistakes the line got right
    lr = wrong[~wrong.line_wrong]
    print(f"Mistakes the line got right: {len(lr)}; mean |QB gap| {lr.qb_gap.abs().mean():.3f} vs all dev {d.qb_gap.abs().mean():.3f}")
    print("\nCalibration of P(home win) on dev:")
    print(d.groupby(pd.cut(d.pw, [0, .3, .4, .5, .6, .7, 1]), observed=True)
           .apply(lambda g: pd.Series({"n": len(g), "predicted": g.pw.mean(), "actual": (g.margin > 0).mean()})).round(3))
    print(f"\nPredicted margin SD {d.mm.std():.2f} (midterm {d.mm_midterm.std():.2f}) vs line SD {d.spread_line.std():.2f}")
    # specific midterm examples
    for desc, q in (("ARI-CAR 2021 wk10 (McCoy)", (d.season == 2021) & (d.week == 10) & (d.home == "ARI")),
                    ("CLE-CIN 2021 wk18 (resting)", (d.season == 2021) & (d.week == 18) & (d.home == "CLE")),
                    ("NO-CIN 2022 wk6 (Dalton)", (d.season == 2022) & (d.week == 6) & (d.home == "NO")),
                    ("JAX-BUF 2021 wk9 (upset)", (d.season == 2021) & (d.week == 9) & (d.home == "JAX"))):
        r = d[q].iloc[0]
        print(f"{desc}: final margin {r.mm:+.1f} P(home) {r.pw:.2f} | midterm margin {r.mm_midterm:+.1f} | line {r.spread_line:+.1f} | "
              f"actual {r.home_score:.0f}-{r.away_score:.0f} | QB ratings {r.h_qb_rating:.3f} vs {r.a_qb_rating:.3f}")
