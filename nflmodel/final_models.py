"""Final-report models: discrete score head MLP, LightGBM baseline, seed ensembles, calibration.

Every score model here produces, for each game, a joint probability table P[h, a] over final
scores h, a in 0..MAXPTS (MAXPTS means "MAXPTS or more"). Winner, spread and total predictions
are all read off that one table, so they are always consistent.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightgbm as lgb
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

MAXPTS = 60
PTS = np.arange(MAXPTS + 1)
MARGIN = PTS[:, None] - PTS[None, :]          # MARGIN[h, a] = h - a
TOTAL = PTS[:, None] + PTS[None, :]


# ---------------- metrics from a joint score table ----------------
def _prob_gt(P, grid, line):
    """P(grid > line | grid != line) for each game (pushes removed); P: (n, 61, 61)."""
    line = np.asarray(line, dtype=float)[:, None, None]
    above = (P * (grid[None] > line)).sum((1, 2))
    below = (P * (grid[None] < line)).sum((1, 2))
    return above / np.maximum(above + below, 1e-12)


def _median(P, grid):
    """Median of grid (margin or total) under each game's table."""
    vals = np.unique(grid)
    flat = np.stack([(P * (grid[None] == v)).sum((1, 2)) for v in vals], 1)
    cdf = flat.cumsum(1)
    return vals[(cdf < 0.5).sum(1)]


def summarize_joint(P, d):
    """Per-game predictions from joint tables P (n, 61, 61) for games d (lines may be NaN)."""
    pw = _prob_gt(P, MARGIN, np.zeros(len(d)))
    spread = d.spread_line.fillna(0).values
    total = d.total_line.fillna(0).values
    return dict(
        pw=pw, mm=_median(P, MARGIN), tm=_median(P, TOTAL),
        pc=np.where(d.spread_line.notna(), _prob_gt(P, MARGIN, spread), np.nan),
        po=np.where(d.total_line.notna(), _prob_gt(P, TOTAL, total), np.nan),
        mean_margin=(P * MARGIN[None]).sum((1, 2)), mean_total=(P * TOTAL[None]).sum((1, 2)),
    )


def score_nll(P, d):
    """Average -log P(actual final score), scores capped at MAXPTS. Comparable across score models."""
    h = np.minimum(d.home_score.values.astype(int), MAXPTS)
    a = np.minimum(d.away_score.values.astype(int), MAXPTS)
    p = P[np.arange(len(d)), h, a]
    return float(-np.log(np.maximum(p, 1e-12)).mean())


def joint_metrics(P, d, pw=None):
    """Same metrics as the midterm, plus the discrete score NLL. pw overrides P(win) (calibration)."""
    from .models import metrics
    s = summarize_joint(P, d)
    if pw is not None:
        s["pw"] = pw
    m = metrics(d, s["pw"], s["mm"], s["tm"], s["pc"], s["po"])
    m["score_nll"] = score_nll(P, d)
    return m, s


# ---------------- bivariate normal -> discrete table (for the midterm model) ----------------
def normal_to_joint(mu, sig, rho):
    """Discretize each game's bivariate normal on the integer grid (pdf at grid points, normalized)."""
    h = PTS[None, :, None].astype(float)
    a = PTS[None, None, :].astype(float)
    zh = (h - mu[:, 0, None, None]) / sig[:, 0, None, None]
    za = (a - mu[:, 1, None, None]) / sig[:, 1, None, None]
    r = rho[:, None, None]
    logp = -(zh ** 2 - 2 * r * zh * za + za ** 2) / (2 * (1 - r ** 2))
    P = np.exp(logp - logp.max((1, 2), keepdims=True))
    return P / P.sum((1, 2), keepdims=True)


# ---------------- discrete score head MLP ----------------
class DiscreteScoreNet(nn.Module):
    """features -> two softmaxes over 0..MAXPTS points (home, away)."""

    def __init__(self, k, h, drop):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(k, h), nn.ReLU(), nn.Dropout(drop),
                                  nn.Linear(h, h), nn.ReLU(), nn.Dropout(drop))
        self.home = nn.Linear(h, MAXPTS + 1)
        self.away = nn.Linear(h, MAXPTS + 1)

    def forward(self, x):
        z = self.body(x)
        return self.home(z), self.away(z)


def _soft_targets(y, smooth):
    """One-hot scores, optionally mixed with a Gaussian kernel (sd 2 pts) around the true score."""
    y = np.minimum(y.astype(int), MAXPTS)
    T = np.eye(MAXPTS + 1)[y]
    if smooth > 0:
        K = norm.pdf(PTS[None, :], loc=y[:, None], scale=2.0)
        T = (1 - smooth) * T + smooth * K / K.sum(1, keepdims=True)
    return torch.tensor(T, dtype=torch.float32)


def _season_weights(d, halflife):
    if not halflife:
        return np.ones(len(d))
    return 0.5 ** ((d.season.max() - d.season.values) / halflife)


def fit_discrete(tr, dv, feats, h=64, wd=1e-2, drop=0.2, lr=1e-3, smooth=0.0, halflife=None,
                 seed=0, epochs=300, patience=25):
    """Adam on cross-entropy of the actual home and away scores; early stopping on dev score NLL."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    sc = StandardScaler().fit(tr[feats])
    X = torch.tensor(sc.transform(tr[feats]), dtype=torch.float32)
    Th, Ta = _soft_targets(tr.home_score.values, smooth), _soft_targets(tr.away_score.values, smooth)
    W = torch.tensor(_season_weights(tr, halflife), dtype=torch.float32)
    W = W / W.mean()
    Xv = torch.tensor(sc.transform(dv[feats]), dtype=torch.float32)
    yh = torch.tensor(np.minimum(dv.home_score.values, MAXPTS).astype(int))
    ya = torch.tensor(np.minimum(dv.away_score.values, MAXPTS).astype(int))
    net = DiscreteScoreNet(len(feats), h, drop)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    best, best_state, best_ep, bad = 1e9, None, 0, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 128):
            b = perm[i:i + 128]
            opt.zero_grad()
            lh, la = net(X[b])
            loss = -(W[b] * ((Th[b] * F.log_softmax(lh, 1)).sum(1) + (Ta[b] * F.log_softmax(la, 1)).sum(1))).mean()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            lh, la = net(Xv)
            vl = (F.cross_entropy(lh, yh) + F.cross_entropy(la, ya)).item()
        if vl < best - 1e-4:
            best, best_state, best_ep, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, ep, 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return net, sc, best, best_ep


def predict_discrete(net, sc, d, feats):
    """Joint tables (n, 61, 61) = outer product of the two predicted score distributions."""
    net.eval()
    with torch.no_grad():
        lh, la = net(torch.tensor(sc.transform(d[feats]), dtype=torch.float32))
    ph, pa = F.softmax(lh, 1).numpy(), F.softmax(la, 1).numpy()
    return ph[:, :, None] * pa[:, None, :]


def fit_ensemble(tr, dv, feats, seeds=range(5), **hp):
    return [fit_discrete(tr, dv, feats, seed=s, **hp)[:2] for s in seeds]


def predict_ensemble(models, d, feats):
    """Average of the seeds' joint tables (a mixture distribution)."""
    return np.mean([predict_discrete(net, sc, d, feats) for net, sc in models], 0)


# ---------------- Platt calibration of P(home win) ----------------
class WinCalibrator:
    """Logistic regression on logit(P(win)), fit on dev games."""

    def fit(self, pw, d):
        m = d.margin.values != 0
        self.lr = LogisticRegression(C=1e6).fit(_logit(pw[m])[:, None], d.margin.values[m] > 0)
        return self

    def __call__(self, pw):
        return self.lr.predict_proba(_logit(pw)[:, None])[:, 1]


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ---------------- LightGBM per-target baseline ----------------
def fit_lightgbm(tr, dv, feats, num_leaves=15, min_child_samples=50, learning_rate=0.03, seed=0):
    """Win classifier + margin and total regressors, each with early stopping on dev.
    Cover/over probabilities: normal around the prediction with the dev residual SD."""
    common = dict(num_leaves=num_leaves, min_child_samples=min_child_samples, learning_rate=learning_rate,
                  n_estimators=3000, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  random_state=seed, verbose=-1)
    cb = [lgb.early_stopping(100, verbose=False)]
    t2, d2 = tr[tr.margin != 0], dv[dv.margin != 0]
    clf = lgb.LGBMClassifier(**common).fit(t2[feats], t2.margin > 0, eval_X=(d2[feats],), eval_y=(d2.margin > 0,), callbacks=cb)
    rm = lgb.LGBMRegressor(**common).fit(tr[feats], tr.margin, eval_X=(dv[feats],), eval_y=(dv.margin,), callbacks=cb)
    rt = lgb.LGBMRegressor(**common).fit(tr[feats], tr.tot, eval_X=(dv[feats],), eval_y=(dv.tot,), callbacks=cb)
    sd_m = np.std(dv.margin - rm.predict(dv[feats]))
    sd_t = np.std(dv.tot - rt.predict(dv[feats]))
    return dict(clf=clf, rm=rm, rt=rt, sd_m=sd_m, sd_t=sd_t, feats=feats)


def lightgbm_metrics(m, d):
    from .models import metrics
    f = m["feats"]
    pm, pt = m["rm"].predict(d[f]), m["rt"].predict(d[f])
    pc = 1 - norm.cdf((d.spread_line.values - pm) / m["sd_m"])
    po = 1 - norm.cdf((d.total_line.values - pt) / m["sd_t"])
    return metrics(d, m["clf"].predict_proba(d[f])[:, 1], pm, pt, pc, po)
