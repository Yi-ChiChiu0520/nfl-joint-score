"""Step 8 (final report): every model on dev / test / 2026 forward games, seed variance, feature
ablation, paired bootstrap CIs, subgroup results. Writes results/final_results.json,
results/final_tables.md and per-game predictions (results/final_preds_{dev,test,forward}.parquet)."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
import json
import warnings
import numpy as np
import pandas as pd
import torch
from nflmodel.models import (load_games, split, home_baseline, elo_baseline, vegas_reference, linear_baseline,
                             fit_mlp, predict_mlp, metrics, STATCOLS, CTX, QB, QB_RATING, INJURY, SEASON_CTX,
                             ALL_FEATURES, FULL_FEATURES, FINAL_FEATURES)
from nflmodel.final_models import (fit_discrete, predict_discrete, fit_ensemble, predict_ensemble, joint_metrics,
                                   summarize_joint, normal_to_joint, WinCalibrator, fit_lightgbm, lightgbm_metrics)
from nflmodel.paths import RESULTS

warnings.filterwarnings("ignore")
ALPHA = 0.15
HP_NORMAL = dict(h=64, wd=1e-2, drop=0.2)                                     # midterm choice
HP_DISCRETE = dict(h=32, wd=1e-3, drop=0.5, smooth=0.1, halflife=None)        # 07_final_sweep.py
HP_LGBM = dict(num_leaves=31, min_child_samples=100, learning_rate=0.03)      # 07_final_sweep.py


def normal_joint(net, sc, d, feats):
    net.eval()
    with torch.no_grad():
        mu, sig, rho = net(torch.tensor(sc.transform(d[feats]), dtype=torch.float32))
    return normal_to_joint(mu.numpy(), sig.numpy(), rho.numpy())


def normal_metrics(net, sc, d, feats):
    m, p = predict_mlp(net, sc, d, feats)          # midterm (continuous) metrics ...
    m["score_nll"] = joint_metrics(normal_joint(net, sc, d, feats), d)[0]["score_nll"]  # ... + comparable NLL
    return m, p


if __name__ == "__main__":
    tr, dv, te, fw = split(load_games(ALPHA))
    sets = {"dev": dv, "test": te, "forward_2026": fw}
    res = {nm: {} for nm in sets}

    # --- baselines ---
    lgbm = fit_lightgbm(tr, dv, FINAL_FEATURES, **HP_LGBM)
    for nm, d in sets.items():
        res[nm]["Home team"] = home_baseline(d)
        res[nm]["Elo"] = elo_baseline(d)
        res[nm]["Linear, midterm features"] = linear_baseline(tr, d, ALL_FEATURES)
        res[nm]["Linear, final features"] = linear_baseline(tr, d, FINAL_FEATURES)
        res[nm]["LightGBM, final features"] = lightgbm_metrics(lgbm, d)

    # --- midterm model (bivariate normal) with midterm and full features ---
    for label, feats in (("Normal MLP, midterm features", ALL_FEATURES), ("Normal MLP, final features", FINAL_FEATURES)):
        net, sc, _, _ = fit_mlp(tr, dv, feats, seed=0, **HP_NORMAL)
        for nm, d in sets.items():
            res[nm][label] = normal_metrics(net, sc, d, feats)[0]
        if label.endswith("midterm features"):
            mid_net, mid_sc = net, sc

    # --- discrete score head: single seeds, 5-seed ensemble, ensemble + calibration ---
    seed_models, seed_runs = [], []
    for s in range(5):
        net, sc, _, ep = fit_discrete(tr, dv, FINAL_FEATURES, seed=s, **HP_DISCRETE)
        seed_models.append((net, sc))
        seed_runs.append({nm: joint_metrics(predict_discrete(net, sc, d, FINAL_FEATURES), d)[0] for nm, d in sets.items()})
    seed_sd = {nm: {k: float(np.std([r[nm][k] for r in seed_runs])) for k in seed_runs[0][nm]} for nm in sets}
    joints = {nm: predict_ensemble(seed_models, d, FINAL_FEATURES) for nm, d in sets.items()}
    dev_pw = summarize_joint(joints["dev"], dv)["pw"]
    calib = WinCalibrator().fit(dev_pw, dv)
    # Is calibration worth it? Check on dev by fitting on one dev season and scoring the other.
    calib_cv = {}
    for fit_season, eval_season in ((2021, 2022), (2022, 2021)):
        fm, em = (dv.season == fit_season).values, (dv.season == eval_season).values
        c = WinCalibrator().fit(dev_pw[fm], dv[fm])
        d_e = dv[em]
        nt_e = d_e.margin.values != 0
        y_e = (d_e.margin.values > 0)[nt_e]
        from sklearn.metrics import log_loss as _ll
        calib_cv[f"fit {fit_season} -> eval {eval_season}"] = dict(
            raw=float(_ll(y_e, dev_pw[em][nt_e])), calibrated=float(_ll(y_e, c(dev_pw[em])[nt_e])))
    preds = {}
    for nm, d in sets.items():
        res[nm]["Discrete MLP (seed 0)"] = seed_runs[0][nm]
        m, s = joint_metrics(joints[nm], d)
        res[nm]["Discrete MLP, 5-seed ensemble"] = m
        pw_cal = calib(s["pw"])
        res[nm]["Ensemble + Platt calibration"] = joint_metrics(joints[nm], d, pw=pw_cal)[0]
        res[nm]["Vegas closing line (ref.)"] = vegas_reference(d)
        # per-game predictions for analysis
        _, mp = predict_mlp(mid_net, mid_sc, d, ALL_FEATURES)
        out = d.copy()
        for k, v in s.items():
            out[k] = v
        out["pw_cal"] = pw_cal
        out["pw_midterm"], out["mm_midterm"] = mp["pw"], mp["mm"]
        hh = np.minimum(d.home_score.fillna(0).values.astype(int), 60)
        aa = np.minimum(d.away_score.fillna(0).values.astype(int), 60)
        rows_ = np.arange(len(d))
        out["p_score_final"] = joints[nm][rows_, hh, aa]
        out["p_score_midterm"] = normal_joint(mid_net, mid_sc, d, ALL_FEATURES)[rows_, hh, aa]
        # the final model's most likely home and away scores (marginal modes), for error analysis
        out["mode_home"] = joints[nm].sum(2).argmax(1)
        out["mode_away"] = joints[nm].sum(1).argmax(1)
        out.to_parquet(RESULTS / f"final_preds_{nm.split('_')[0]}.parquet")
        if nm == "test":   # average predicted score distributions, for the score-distribution figure
            Pn = normal_joint(mid_net, mid_sc, d, ALL_FEATURES)
            np.savez(RESULTS / "test_score_marginals.npz",
                     final_home=joints[nm].sum(2).mean(0), final_away=joints[nm].sum(1).mean(0),
                     normal_home=Pn.sum(2).mean(0), normal_away=Pn.sum(1).mean(0),
                     actual_home=d.home_score.values, actual_away=d.away_score.values)
        preds[nm] = out

    # --- feature ablation with the discrete head (mean of 3 seeds) ---
    groups = {
        "Team stats + context": STATCOLS + CTX,
        "+ QB-change flag (midterm set)": ALL_FEATURES,
        "+ QB rating": ALL_FEATURES + QB_RATING,
        "+ injury report": ALL_FEATURES + QB_RATING + INJURY,
        "+ season context (full)": FULL_FEATURES,
    }
    ablation = {}
    for g, f in groups.items():
        runs = []
        for s in range(3):
            net, sc, _, _ = fit_discrete(tr, dv, f, seed=s, **HP_DISCRETE)
            runs.append({nm: joint_metrics(predict_discrete(net, sc, d, f), d)[0] for nm, d in (("dev", dv), ("test", te))})
        ablation[g] = {nm: {k: float(np.mean([r[nm][k] for r in runs])) for k in runs[0][nm]} for nm in ("dev", "test")}
        print(f"ablation {g}: test score NLL {ablation[g]['test']['score_nll']:.4f}, log loss {ablation[g]['test']['ll']:.4f}", flush=True)

    # --- paired bootstrap on test: final vs midterm MLP, Elo and Vegas ---
    t = preds["test"]
    rng = np.random.default_rng(0)
    nt = (t.margin != 0).values
    y = (t.margin > 0).values.astype(float)
    elo_p = 1 / (1 + 10 ** (-t.elo_diff.values / 400))
    from scipy.stats import norm
    veg_p = norm.cdf(t.spread_line.values / 13.5)
    ll = lambda p: -(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1)))
    L = {"final": ll(t.pw.values), "midterm": ll(t.pw_midterm.values), "elo": ll(elo_p), "vegas": ll(veg_p)}
    A = {"final": ((t.pw.values > .5) == y), "midterm": ((t.pw_midterm.values > .5) == y), "elo": ((elo_p > .5) == y),
         "vegas": ((veg_p > .5) == y)}
    cov = t.margin.values - t.spread_line.values
    ov = t.tot.values - t.total_line.values
    idx = np.where(nt)[0]
    B = [rng.choice(idx, len(idx)) for _ in range(2000)]
    ci = lambda f: [float(x) for x in np.percentile([f(b) for b in B], [2.5, 97.5])]
    boot = {
        "acc_final": ci(lambda b: A["final"][b].mean()),
        "acc_vegas": ci(lambda b: A["vegas"][b].mean()),
        "ll_diff_final_minus_midterm": ci(lambda b: (L["final"][b] - L["midterm"][b]).mean()),
        "ll_diff_final_minus_elo": ci(lambda b: (L["final"][b] - L["elo"][b]).mean()),
        "ll_diff_final_minus_vegas": ci(lambda b: (L["final"][b] - L["vegas"][b]).mean()),
        "acc_diff_final_minus_midterm": ci(lambda b: (A["final"][b].astype(float) - A["midterm"][b]).mean()),
    }
    sn = -np.log(np.maximum(t.p_score_final.values, 1e-12)) + np.log(np.maximum(t.p_score_midterm.values, 1e-12))
    Ball = [rng.choice(len(t), len(t)) for _ in range(2000)]
    boot["score_nll_diff_final_minus_midterm"] = [float(x) for x in np.percentile([sn[b].mean() for b in Ball], [2.5, 97.5])]
    cm, om = cov != 0, ov != 0
    ci_idx = lambda mask: [rng.choice(np.where(mask)[0], mask.sum()) for _ in range(2000)]
    Bc, Bo = ci_idx(cm), ci_idx(om)
    boot["ats_final"] = [float(x) for x in np.percentile([((t.pc.values[b] > .5) == (cov[b] > 0)).mean() for b in Bc], [2.5, 97.5])]
    boot["ou_final"] = [float(x) for x in np.percentile([((t.po.values[b] > .5) == (ov[b] > 0)).mean() for b in Bo], [2.5, 97.5])]

    # --- subgroups on test ---
    def sub(mask):
        d = t[mask & nt]
        yy = (d.margin > 0).values
        return dict(n=int(len(d)), final=float(((d.pw > .5) == yy).mean()), midterm=float(((d.pw_midterm > .5) == yy).mean()),
                    elo=float(((d.elo_diff > 0) == yy).mean()), vegas=float(((d.spread_line > 0) == yy).mean()))
    qb_change = (t.h_qb_change + t.a_qb_change > 0).values
    subgroups = {"weeks 1-4": sub((t.week <= 4).values), "weeks 5+": sub((t.week > 4).values),
                 "final regular week": sub(t.final_week.values == 1),
                 "a QB changed": sub(qb_change), "no QB change": sub(~qb_change),
                 "starter out (any)": sub((t[[c for c in INJURY if c.endswith(('_qb', '_ol', '_skill', '_front', '_secondary'))]].sum(axis=1) > 0).values)}

    balance = {nm: dict(games=len(d), home_win=float((d.margin > 0).mean()), ties=int((d.margin == 0).sum()),
                        home_covered=float((d.margin > d.spread_line).mean()), pushes=int((d.margin == d.spread_line).sum()),
                        over=float((d.tot > d.total_line).mean()), total_pushes=int((d.tot == d.total_line).sum()))
               for nm, d in (("train", tr), ("dev", dv), ("test", te), ("forward_2026", fw))}
    out = dict(results=res, discrete_seed_sd=seed_sd, calibration_cv=calib_cv,
               platt=dict(slope=float(calib.lr.coef_[0, 0]), intercept=float(calib.lr.intercept_[0])), ablation=ablation, bootstrap=boot, subgroups=subgroups,
               balance=balance, forward_weeks=[int(fw.week.min()), int(fw.week.max())],
               lgbm_trees=dict(win=int(lgbm["clf"].best_iteration_), margin=int(lgbm["rm"].best_iteration_), total=int(lgbm["rt"].best_iteration_)))
    json.dump(out, open(RESULTS / "final_results.json", "w"), indent=2)

    cols = {"ll": "Log loss", "acc": "Acc", "mae_m": "MAE margin", "mae_t": "MAE total", "ats": "ATS", "ou": "O/U",
            "nll": "NLL (cont.)", "score_nll": "Score NLL"}
    md = []
    for nm, d in sets.items():
        md += [f"## {nm} ({len(d)} games)", pd.DataFrame(res[nm]).T.rename(columns=cols).round(4).to_markdown(), ""]
    md += ["## Discrete MLP seed SD", pd.DataFrame(seed_sd).round(4).to_markdown(), ""]
    md += ["## Calibration check on dev (win log loss)", pd.DataFrame(calib_cv).T.round(4).to_markdown(),
           f"Platt fit on all dev: slope {calib.lr.coef_[0, 0]:.3f}, intercept {calib.lr.intercept_[0]:.3f}", ""]
    for nm in ("dev", "test"):
        md += [f"## Ablation ({nm}, discrete head, mean of 3 seeds)",
               pd.DataFrame({g: v[nm] for g, v in ablation.items()}).T.rename(columns=cols).round(4).to_markdown(), ""]
    md += ["## Paired bootstrap 95% CIs (test)", *(f"- {k}: [{a:.4f}, {b:.4f}]" for k, (a, b) in boot.items()), ""]
    md += ["## Test subgroups (winner accuracy)", pd.DataFrame(subgroups).T.round(3).to_markdown(), ""]
    md += ["## Label balance", pd.DataFrame(balance).T.round(3).to_markdown()]
    (RESULTS / "final_tables.md").write_text("\n".join(md))
    print("\n".join(md))
