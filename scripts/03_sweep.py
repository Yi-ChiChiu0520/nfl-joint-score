"""Step 3: dev-set hyperparameter grid for the linear models and the MLP -> results/sweep.csv."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
import itertools
import pandas as pd
from nflmodel.models import load_games, split, linear_baseline, fit_mlp, predict_mlp, ALL_FEATURES
from nflmodel.paths import RESULTS

if __name__ == "__main__":
    rows = []
    for a in (0.1, 0.15, 0.25):
        tr, dv, _, _ = split(load_games(a))
        for C in (0.01, 0.1, 1.0):
            for lam in (1, 10, 100, 1000):
                rows.append(dict(model="linear", alpha=a, C=C, ridge=lam, **linear_baseline(tr, dv, ALL_FEATURES, C, lam)))
        for h, wd, dr in itertools.product((16, 32, 64), (1e-4, 1e-3, 1e-2), (0.0, 0.2, 0.5)):
            net, sc, _, ep = fit_mlp(tr, dv, h=h, wd=wd, drop=dr)
            m, _ = predict_mlp(net, sc, dv)
            rows.append(dict(model="mlp", alpha=a, h=h, wd=wd, drop=dr, best_epoch=ep, **m))
            print(f"alpha={a} h={h} wd={wd} drop={dr}: dev NLL {m['nll']:.4f} (epoch {ep})", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(RESULTS / "sweep.csv", index=False)
    m = r[r.model == "mlp"]
    print("\nBest dev NLL per value:")
    for col in ("alpha", "h", "wd", "drop"):
        print(f"  {col}: " + ", ".join(f"{k}={v:.4f}" for k, v in m.groupby(col).nll.min().items()))
