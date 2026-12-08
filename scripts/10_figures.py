"""Step 10 (final report): figures -> results/figures/*.pdf"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from nflmodel.paths import RESULTS

OUT = RESULTS / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "serif", "axes.titlesize": 8.5})
INK, BLUE, ORANGE, GRAY = "#222222", "#1f6fb4", "#e07b00", "#9a9a9a"

# ---- Figure 1: predicted vs actual score distribution (test) ----
m = np.load(RESULTS / "test_score_marginals.npz")
pts = np.arange(61)
actual = np.concatenate([m["actual_home"], m["actual_away"]]).astype(int)
freq = np.bincount(np.minimum(actual, 60), minlength=61) / len(actual)
pred_final = (m["final_home"] + m["final_away"]) / 2
pred_norm = (m["normal_home"] + m["normal_away"]) / 2
fig, ax = plt.subplots(figsize=(3.4, 2.1))
ax.bar(pts, freq, color=GRAY, width=0.85, label="Actual (test, 1,710 team scores)")
ax.plot(pts, pred_final, color=BLUE, lw=1.4, marker="o", ms=2, label="Discrete head (final)")
ax.plot(pts, pred_norm, color=ORANGE, lw=1.4, ls="--", label="Bivariate normal (midterm)")
for k in (3, 7, 10, 14, 17, 20, 24, 27, 31):
    ax.text(k, freq[k] + 0.003, str(k), ha="center", fontsize=6, color=INK)
ax.set_xlim(-1, 50)
ax.set_ylim(0, 0.118)
ax.set_xlabel("Points scored by one team")
ax.set_ylabel("Share of team scores")
ax.legend(frameon=False, fontsize=6.5, loc="upper right", ncol=1, borderaxespad=0.1)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "score_distribution.pdf")

# ---- Figure 2: reliability of P(home win) on test ----
t = pd.read_parquet(RESULTS / "final_preds_test.parquet")
t = t[t.margin != 0]
y = (t.margin > 0).values
series = [("Final model", t.pw.values, BLUE, "o"), ("Midterm MLP", t.pw_midterm.values, ORANGE, "s"),
          ("Vegas line", norm.cdf(t.spread_line.values / 13.5), INK, "^")]
bins = np.array([0, .3, .4, .5, .6, .7, .8, 1])
fig, ax = plt.subplots(figsize=(3.0, 2.4))
ax.plot([0, 1], [0, 1], color=GRAY, lw=0.8, ls=":")
for name, p, c, mk in series:
    idx = np.digitize(p, bins[1:-1])
    xs = [p[idx == i].mean() for i in range(len(bins) - 1) if (idx == i).sum() >= 15]
    ys = [y[idx == i].mean() for i in range(len(bins) - 1) if (idx == i).sum() >= 15]
    ax.plot(xs, ys, color=c, marker=mk, ms=3.5, lw=1.1, label=name)
ax.set_xlabel("Predicted P(home win)")
ax.set_ylabel("Observed home win rate")
ax.set_xlim(0.1, 0.95)
ax.set_ylim(0.1, 0.95)
ax.legend(frameon=False, fontsize=6.5, loc="upper left")
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "reliability.pdf")
print("saved", sorted(p.name for p in OUT.iterdir()))
