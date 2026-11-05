"""Step 4: final models on dev/test/forward, seed variance, ablation, bootstrap CIs, early weeks.
Writes results/results.json, results/tables.md and results/dev_predictions.parquet."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
import json
import numpy as np
import pandas as pd
from nflmodel.models import (load_games, split, home_baseline, elo_baseline, vegas_reference, linear_baseline,
                             fit_mlp, predict_mlp, STATCOLS, CTX, ALL_FEATURES)
from nflmodel.paths import RESULTS

ALPHA = 0.15
HP = dict(h=64, wd=1e-2, drop=0.2)  # chosen on dev in 03_sweep.py

if __name__ == "__main__":
    tr, dv, te, fw = split(load_games(ALPHA))
    sets = {"dev": dv, "test": te, "forward_2026": fw}

    # baselines
    main = {nm: {"Home team": home_baseline(d), "Elo": elo_baseline(d),
                 "Linear (LogReg+Ridge)": linear_baseline(tr, d),
                 "Vegas closing line (ref.)": vegas_reference(d)} for nm, d in sets.items()}

    # MLP, 5 seeds (table reports seed 0, plus SD across seeds)
    seed_runs = []
    for sd in range(5):
        net, sc, _, _ = fit_mlp(tr, dv, seed=sd, **HP)
        seed_runs.append({nm: predict_mlp(net, sc, d)[0] for nm, d in sets.items()})
        if sd == 0:
            net0, sc0 = net, sc
    seed_sd = {nm: {k: float(np.std([r[nm][k] for r in seed_runs])) for k in seed_runs[0][nm]} for nm in sets}
    for nm in sets:
        main[nm]["Bivariate-normal MLP"] = seed_runs[0][nm]

    # ablation: add feature groups one at a time (mean of 3 seeds)
    groups = {"Team EPA/points + context": [c for c in STATCOLS + CTX if c != "elo_diff"],
              "+ Elo": STATCOLS + CTX, "+ QB-change flag": ALL_FEATURES}
    ablation = {}
    for g, f in groups.items():
        runs = []
        for sd in range(3):
            net, sc, _, _ = fit_mlp(tr, dv, f, seed=sd, **HP)
            runs.append({nm: predict_mlp(net, sc, d, f)[0] for nm, d in (("dev", dv), ("test", te))})
        ablation[g] = {nm: {k: float(np.mean([r[nm][k] for r in runs])) for k in runs[0][nm]} for nm in ("dev", "test")}

    # bootstrap 95% CIs on test (seed-0 MLP and the line)
    _, P = predict_mlp(net0, sc0, te)
    rng = np.random.default_rng(0)
    y = (te.margin > 0).values
    nt = te.margin.values != 0
    cov = te.margin.values - te.spread_line.values
    ov = te.tot.values - te.total_line.values
    line = te.spread_line.values

    def boot(f, mask, n=2000):
        idx = np.where(mask)[0]
        return np.percentile([f(rng.choice(idx, len(idx))) for _ in range(n)], [2.5, 97.5]).tolist()

    ci = {"mlp_acc": boot(lambda i: np.mean((P["pw"][i] > .5) == y[i]), nt),
          "mlp_ats": boot(lambda i: np.mean((P["pc"][i] > .5) == (cov[i] > 0)), cov != 0),
          "mlp_ou": boot(lambda i: np.mean((P["po"][i] > .5) == (ov[i] > 0)), ov != 0),
          "vegas_acc": boot(lambda i: np.mean((line[i] > 0) == y[i]), nt)}

    # early season vs rest (test)
    weeks = {}
    for lab, m in (("weeks 1-4", te.week <= 4), ("weeks 5+", te.week > 4)):
        d = te[m]
        weeks[lab] = {"n": int(m.sum()), "mlp": predict_mlp(net0, sc0, d)[0], "elo": elo_baseline(d), "vegas": vegas_reference(d)}

    # label balance per split
    balance = {nm: dict(games=len(d), home_win=float((d.margin > 0).mean()), ties=int((d.margin == 0).sum()),
                        home_covered=float((d.margin > d.spread_line).mean()), pushes=int((d.margin == d.spread_line).sum()),
                        over=float((d.tot > d.total_line).mean()), total_pushes=int((d.tot == d.total_line).sum()))
               for nm, d in (("train", tr), ("dev", dv), ("test", te), ("forward_2026", fw))}

    # dev predictions for error analysis
    _, Pd = predict_mlp(net0, sc0, dv)
    dd = dv.copy()
    for k, v in Pd.items():
        dd[k] = v
    dd.to_parquet(RESULTS / "dev_predictions.parquet")

    out = dict(main=main, mlp_seed_sd=seed_sd, ablation=ablation, bootstrap_ci=ci, early_weeks=weeks, balance=balance)
    json.dump(out, open(RESULTS / "results.json", "w"), indent=2)

    # human-readable tables
    cols = {"ll": "Log loss", "acc": "Acc", "mae_m": "MAE margin", "mae_t": "MAE total", "ats": "ATS", "ou": "O/U", "nll": "NLL"}
    md = []
    for nm in sets:
        t = pd.DataFrame(main[nm]).T.rename(columns=cols)
        md += [f"## {nm} ({len(sets[nm])} games)", t.round(3).to_markdown(), ""]
    for nm in ("dev", "test"):
        md += [f"## Ablation ({nm}, mean of 3 seeds)", pd.DataFrame({g: v[nm] for g, v in ablation.items()}).T.rename(columns=cols).round(3).to_markdown(), ""]
    md += ["## Bootstrap 95% CIs (test)", *(f"- {k}: [{a:.3f}, {b:.3f}]" for k, (a, b) in ci.items()), ""]
    md += ["## Early weeks (test)", *(f"- {lab} (n={v['n']}): MLP acc {v['mlp']['acc']:.3f} ll {v['mlp']['ll']:.3f} | "
                                     f"Elo acc {v['elo']['acc']:.3f} ll {v['elo']['ll']:.3f} | Vegas acc {v['vegas']['acc']:.3f}"
                                     for lab, v in weeks.items())]
    (RESULTS / "tables.md").write_text("\n".join(md))
    print("\n".join(md))
