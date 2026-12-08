"""Baselines, the bivariate-normal MLP, and evaluation metrics."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from .features import feature_path

# ---------------- feature groups ----------------
STATCOLS = [f"{s}_{side}_{k}" for s in "ha" for side in "od" for k in ["epa", "sr", "pass_epa", "rush_epa", "pf"]]
CTX = ["elo_diff", "neutral", "rest_diff", "div_game", "dome", "wind", "temp", "h_games", "a_games"]
QB = ["h_qb_change", "a_qb_change"]
ALL_FEATURES = STATCOLS + CTX + QB  # 31 midterm features
# final-report feature groups
QB_RATING = ["h_qb_rating", "a_qb_rating", "h_qb_exp", "a_qb_exp"]
INJURY = [f"{s}_{k}" for s in "ha" for k in ["out_qb", "out_ol", "out_skill", "out_front", "out_secondary", "questionable"]] + ["inj_avail"]
SEASON_CTX = ["playoff", "final_week", "h_winpct", "a_winpct"]
FULL_FEATURES = ALL_FEATURES + QB_RATING + INJURY + SEASON_CTX  # 52 features
FINAL_FEATURES = ALL_FEATURES + QB_RATING  # 35 features: best dev ablation set (scripts/08_final_evaluate.py)


def load_games(alpha=0.15):
    df = pd.read_parquet(feature_path(alpha))
    df = df[df.season >= 2006]  # 2005 is warm-up only
    df["margin"] = df.home_score - df.away_score
    df["tot"] = df.home_score + df.away_score
    return df


def split(df):
    """Season-based splits: train 2006-20, dev 2021-22, test 2023-25, forward = played 2026 games."""
    tr = df[df.season <= 2020]
    dv = df[df.season.isin([2021, 2022])]
    te = df[df.season.isin([2023, 2024, 2025])]
    fw = df[(df.season == 2026) & df.home_score.notna()]
    return tr, dv, te, fw


# ---------------- metrics ----------------
def metrics(d, pwin, mpred, tpred, pcover, pover, nll=None):
    y = (d.margin > 0).astype(float).values
    t = d.tot.values
    nt = d.margin.values != 0                      # ties excluded for the winner
    cov = d.margin.values - d.spread_line.values   # >0 means home covered
    ov = t - d.total_line.values                   # >0 means over
    cm, om = cov != 0, ov != 0                     # pushes excluded
    out = dict(
        ll=log_loss(y[nt], np.clip(pwin[nt], 1e-6, 1 - 1e-6)),
        acc=float(np.mean((pwin[nt] > 0.5) == y[nt])),
        mae_m=float(np.mean(abs(mpred - d.margin.values))),
        mae_t=float(np.mean(abs(tpred - t))),
        ats=float(np.mean((pcover[cm] > 0.5) == (cov[cm] > 0))),
        ou=float(np.mean((pover[om] > 0.5) == (ov[om] > 0))),
    )
    if nll is not None:
        out["nll"] = nll
    return out


# ---------------- baselines ----------------
def home_baseline(d):
    n = len(d)
    return metrics(d, np.full(n, 0.565), np.full(n, 2.0), np.full(n, 44.0), np.ones(n), np.ones(n))


def elo_baseline(d):
    p = 1 / (1 + 10 ** (-d.elo_diff.values / 400))
    m = d.elo_diff.values / 25
    return metrics(d, p, m, np.full(len(d), 44.0), (m > d.spread_line.values).astype(float), np.ones(len(d)))


def vegas_reference(d):
    """Closing line as an upper reference. Its ATS / O-U numbers are meaningless (50% by construction)."""
    s = d.spread_line.values
    return metrics(d, norm.cdf(s / 13.5), s, d.total_line.values, np.full(len(d), 0.5), np.full(len(d), 0.5))


def linear_baseline(tr, d, feats=ALL_FEATURES, C=0.01, ridge_alpha=1000.0):
    sc = StandardScaler().fit(tr[feats])
    X, Xd = sc.transform(tr[feats]), sc.transform(d[feats])
    t2 = tr[tr.margin != 0]
    lr = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(t2[feats]), t2.margin > 0)
    rm = Ridge(alpha=ridge_alpha).fit(X, tr.margin)
    rt = Ridge(alpha=ridge_alpha).fit(X, tr.tot)
    pm, pt = rm.predict(Xd), rt.predict(Xd)
    sd_m = np.std(tr.margin - rm.predict(X))
    sd_t = np.std(tr.tot - rt.predict(X))
    pc = 1 - norm.cdf((d.spread_line.values - pm) / sd_m)
    po = 1 - norm.cdf((d.total_line.values - pt) / sd_t)
    return metrics(d, lr.predict_proba(Xd)[:, 1], pm, pt, pc, po)


# ---------------- bivariate-normal MLP ----------------
class ScoreNet(nn.Module):
    """features -> (mu_h, mu_a, sigma_h, sigma_a, rho) of a bivariate normal over (home pts, away pts)."""

    def __init__(self, k, h, drop):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(k, h), nn.ReLU(), nn.Dropout(drop),
                               nn.Linear(h, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, 5))

    def forward(self, x):
        o = self.f(x)
        mu = 22 + 5 * o[:, :2]
        sig = 10 * torch.exp(0.3 * o[:, 2:4])
        rho = 0.5 * torch.tanh(o[:, 4])
        return mu, sig, rho


def bvn_nll(mu, sig, rho, y):
    z = (y - mu) / sig
    q = (z[:, 0] ** 2 - 2 * rho * z[:, 0] * z[:, 1] + z[:, 1] ** 2) / (1 - rho ** 2)
    return (np.log(2 * np.pi) + torch.log(sig).sum(1) + 0.5 * torch.log(1 - rho ** 2) + 0.5 * q).mean()


def _tensors(sc, d, feats):
    X = torch.tensor(sc.transform(d[feats]), dtype=torch.float32)
    Y = torch.tensor(d[["home_score", "away_score"]].values, dtype=torch.float32)
    return X, Y


def fit_mlp(tr, dv, feats=ALL_FEATURES, h=64, wd=1e-2, drop=0.2, lr=1e-3, seed=0, epochs=300, patience=25):
    """Adam on score NLL; early stopping on dev NLL. Returns (net, scaler, best_dev_nll, best_epoch)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    sc = StandardScaler().fit(tr[feats])
    X, Y = _tensors(sc, tr, feats)
    Xv, Yv = _tensors(sc, dv, feats)
    net = ScoreNet(len(feats), h, drop)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    best, best_state, best_ep, bad = 1e9, None, 0, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 128):
            b = perm[i:i + 128]
            opt.zero_grad()
            loss = bvn_nll(*net(X[b]), Y[b])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = bvn_nll(*net(Xv), Yv).item()
        if vl < best - 1e-4:
            best, best_state, best_ep, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, ep, 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return net, sc, best, best_ep


def predict_mlp(net, sc, d, feats=ALL_FEATURES, score=True):
    """Returns (metrics, per-game predictions dict). score=False skips metrics (for unplayed games)."""
    net.eval()
    X = torch.tensor(sc.transform(d[feats]), dtype=torch.float32)
    with torch.no_grad():
        mu, sig, rho = net(X)
        if score:
            Y = torch.tensor(d[["home_score", "away_score"]].values, dtype=torch.float32)
            nll = bvn_nll(mu, sig, rho, Y).item()
    mu, sig, rho = mu.numpy(), sig.numpy(), rho.numpy()
    # margin = H - A and total = H + A are normal with these means / SDs
    mm = mu[:, 0] - mu[:, 1]
    ms = np.sqrt(sig[:, 0] ** 2 + sig[:, 1] ** 2 - 2 * rho * sig[:, 0] * sig[:, 1])
    tm = mu[:, 0] + mu[:, 1]
    ts = np.sqrt(sig[:, 0] ** 2 + sig[:, 1] ** 2 + 2 * rho * sig[:, 0] * sig[:, 1])
    pw = 1 - norm.cdf(-mm / ms)
    pc = 1 - norm.cdf((d.spread_line.values - mm) / ms)   # NaN if no line yet
    po = 1 - norm.cdf((d.total_line.values - tm) / ts)
    preds = dict(pw=pw, mm=mm, tm=tm, pc=pc, po=po, ms=ms, ts=ts, rho=rho)
    return (metrics(d, pw, mm, tm, pc, po, nll) if score else None), preds
