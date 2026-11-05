"""Step 5: sample dev-set mistakes for manual error analysis -> results/error_sample.csv."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from nflmodel.paths import RESULTS

if __name__ == "__main__":
    d = pd.read_parquet(RESULTS / "dev_predictions.parquet")
    d = d[d.margin != 0].copy()
    d["mlp_wrong"] = (d.pw > .5) != (d.margin > 0)
    d["line_wrong"] = (d.spread_line > 0) != (d.margin > 0)
    wrong = d[d.mlp_wrong]
    sample = wrong.sample(40, random_state=0)
    cols = ["season", "week", "home", "away", "home_qb", "away_qb", "h_qb_change", "a_qb_change",
            "home_score", "away_score", "mm", "spread_line", "pw", "line_wrong"]
    sample[cols].round(2).to_csv(RESULTS / "error_sample.csv", index=False)
    pd.set_option("display.width", 220)
    print(sample[cols].round(2).to_string(index=False))

    print(f"\nMLP wrong on {len(wrong)} of {len(d)} non-tied dev games")
    print(f"Sample: line also wrong {sample.line_wrong.sum()}/40; decided by <=7 pts {(sample.margin.abs() <= 7).sum()}/40 "
          f"(all dev games: {(d.margin.abs() <= 7).mean():.1%})")
    wk18 = d[d.week == 18]
    print(f"Week 18 accuracy: {1 - wk18.mlp_wrong.mean():.1%} ({wk18.mlp_wrong.sum()}/{len(wk18)} wrong) vs overall {1 - d.mlp_wrong.mean():.1%}")
    print(f"Predicted margin SD {d.mm.std():.2f} vs line SD {d.spread_line.std():.2f}; mean rho {d.rho.mean():.3f}")
    print("\nCalibration of P(home win):")
    print(d.groupby(pd.cut(d.pw, [0, .3, .4, .5, .6, .7, 1]), observed=True)
           .apply(lambda g: pd.Series({"n": len(g), "predicted": g.pw.mean(), "actual": (g.margin > 0).mean()})).round(3))
