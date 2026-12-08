"""Step 7 (final report): dev-set hyperparameter grids for the discrete-score MLP and LightGBM
-> results/final_sweep.csv. The MLP is chosen by dev score NLL, LightGBM by dev win log loss."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
import itertools
import warnings
import pandas as pd
from nflmodel.models import load_games, split, FULL_FEATURES
from nflmodel.final_models import fit_discrete, predict_discrete, joint_metrics, fit_lightgbm, lightgbm_metrics
from nflmodel.paths import RESULTS

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    tr, dv, _, _ = split(load_games(0.15))
    rows = []
    grid = itertools.product((32, 64, 128), (1e-3, 1e-2), (0.2, 0.5), (0.0, 0.1), (None, 8))
    for h, wd, drop, smooth, hl in grid:
        net, sc, _, ep = fit_discrete(tr, dv, FULL_FEATURES, h=h, wd=wd, drop=drop, smooth=smooth, halflife=hl)
        m, _ = joint_metrics(predict_discrete(net, sc, dv, FULL_FEATURES), dv)
        rows.append(dict(model="discrete_mlp", h=h, wd=wd, drop=drop, smooth=smooth, halflife=hl or 0, best_epoch=ep, **m))
        print(f"MLP h={h} wd={wd} drop={drop} smooth={smooth} halflife={hl}: score NLL {m['score_nll']:.4f}, "
              f"log loss {m['ll']:.4f} (epoch {ep})", flush=True)
    for nl, mcs, lr in itertools.product((7, 15, 31), (20, 50, 100), (0.01, 0.03)):
        L = fit_lightgbm(tr, dv, FULL_FEATURES, num_leaves=nl, min_child_samples=mcs, learning_rate=lr)
        m = lightgbm_metrics(L, dv)
        rows.append(dict(model="lightgbm", num_leaves=nl, min_child=mcs, lr=lr, trees_win=L["clf"].best_iteration_, **m))
        print(f"LGBM leaves={nl} min_child={mcs} lr={lr}: log loss {m['ll']:.4f}, MAE margin {m['mae_m']:.3f}", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(RESULTS / "final_sweep.csv", index=False)
    mlp = r[r.model == "discrete_mlp"]
    print("\nDiscrete MLP: best dev score NLL per value")
    for col in ("h", "wd", "drop", "smooth", "halflife"):
        print(f"  {col}: " + ", ".join(f"{k}={v:.4f}" for k, v in mlp.groupby(col).score_nll.min().items()))
    print("\nTop 5 MLP configs:\n", mlp.sort_values("score_nll").head(5)[["h", "wd", "drop", "smooth", "halflife", "best_epoch", "score_nll", "ll", "acc"]].round(4).to_string(index=False))
    print("\nTop 5 LightGBM configs:\n", r[r.model == "lightgbm"].sort_values("ll").head(5)[["num_leaves", "min_child", "lr", "trees_win", "ll", "acc", "mae_m"]].round(4).to_string(index=False))
