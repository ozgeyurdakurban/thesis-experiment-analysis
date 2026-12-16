"""
14_figures.py -- the figures of Chapter 3 (PNG, 300 dpi), written to outputs/figures/.

Run it after the analysis scripts, because several figures read their results.
Colours: the first four slots of a colour-blind-safe categorical palette
(blue, orange, teal, violet); text and axes in greys.

  fig_ch3_dynamics.png       contributions over the 18 rounds and by network
  fig_ch3_positions.png      contributions and giving shares by position, with model predictions
  fig_ch3_Dplane.png         the (D1, D2) plane: estimate, confidence region, attainable model set
  fig_ch3_predictions.png    predicted positional differences as functions of sigma
  fig_ch3_threshold.png      H5: centre - leaf contribution against relative intensity
  fig_ch3_profile.png        profile likelihoods of sigma and lambda (step 5)
  fig_ch3_extensions.png     new: logit-choice profile (step 21), simulated power (step 25),
                             centre shift by Star order (step 20)
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.common import load, read_json, group_table, LOG2

warnings.filterwarnings("ignore")
D, Q = load()
D = D[D["adv_dec"] == 0].copy()   # analysis rule: only decisions entered by participants are analysed (69 recorded defaults are not choices)
OUT = config.FIGURES
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "legend.frameon": False,
                     "lines.linewidth": 2, "axes.axisbelow": True})

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=300)
    plt.close(fig)

def mean_ci(s):
    """Mean and half-width of a 95% confidence interval."""
    s = s.dropna()
    return s.mean(), 1.96 * s.std(ddof=1) / np.sqrt(len(s))

# ---- 1. Dynamics --------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
g = D.groupby(["gid", "block_index", "block_round"])["contribution"].mean().reset_index()
for bi in [1, 2, 3]:
    a = g[g["block_index"] == bi].groupby("block_round")["contribution"]
    m, h = a.mean(), 1.96 * a.std() / np.sqrt(a.count())
    x = (bi - 1) * 6 + m.index
    ax[0].plot(x, m.values, color=C1, marker="o", ms=4)
    ax[0].fill_between(x, m - h, m + h, color=C1, alpha=.15, lw=0)
for xv in [6.5, 12.5]:
    ax[0].axvline(xv, color=INK2, lw=.8, ls=":")
ax[0].set_xlabel("Round (blocks of six; network varies across groups)")
ax[0].set_ylabel("Mean contribution (tokens)")
ax[0].set_title("(a) Contributions over the game", fontsize=10, loc="left")
ax[0].set_xticks([1, 6, 7, 12, 13, 18])
ax[0].set_ylim(3, 9)
for tr, col, lab in [("control", C1, "Control"), ("cycle", C2, "Cycle"), ("star", C3, "Star")]:
    a = D[D["treatment"] == tr].groupby(["gid", "block_round"])["contribution"].mean().reset_index().groupby("block_round")["contribution"]
    m = a.mean()
    ax[1].plot(m.index, m.values, color=col, marker="o", ms=4, label=lab)
    ax[1].annotate(lab, (6.1, m.values[-1] + {"star": .13, "cycle": -.13, "control": 0}[tr]), color=INK, fontsize=9, va="center")
ax[1].set_xlabel("Round within block")
ax[1].set_title("(b) By network, averaged over block order", fontsize=10, loc="left")
ax[1].set_xlim(.7, 7.2)
ax[1].set_xticks(range(1, 7))
ax[1].set_ylim(3, 9)
ax[1].legend(loc="lower left", fontsize=8)
save(fig, "fig_ch3_dynamics.png")

# ---- 2. Positions, with Leontief and Cobb-Douglas predictions -------------------------------
GC, GS = group_table(D, "contribution"), group_table(D[D["adv_dec"] == 0], "share")
P = pd.read_csv(config.RESULTS / "12_design_predictions.csv")
le = P[(P["sigma"] == 0) & (P["lam"] == 0)].iloc[0]
cd = P[(P["sigma"] == 1) & (P["lam"] == 0)].iloc[0]
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
pos = [("regular", "Regular\n(Control, Cycle)", C1, "cK"), ("center", "Star centre", C2, "cC"), ("periphery", "Star leaf", C3, "cL")]
for i, (k, lab, col, pc) in enumerate(pos):
    m, h = mean_ci(GC[k])
    ax[0].bar(i, m, width=.55, color=col, edgecolor="white", linewidth=2)
    ax[0].errorbar(i, m, h, color=INK, capsize=3, lw=1)
    ax[0].scatter(i - .18, le[pc], marker="D", s=40, color="white", edgecolor=INK, zorder=5, label="Leontief, $\\lambda=0$" if i == 0 else None)
    ax[0].scatter(i + .18, cd[pc], marker="s", s=40, color=INK2, zorder=5, label="Cobb–Douglas" if i == 0 else None)
    m2, h2 = mean_ci(GS[k])
    ax[1].bar(i, m2, width=.55, color=col, edgecolor="white", linewidth=2)
    ax[1].errorbar(i, m2, h2, color=INK, capsize=3, lw=1)
    lp = le["piL"] if k == "periphery" else le["piC"]
    cp = cd["piL"] if k == "periphery" else cd["piC"]
    ax[1].scatter(i - .18, lp, marker="D", s=40, color="white", edgecolor=INK, zorder=5)
    ax[1].scatter(i + .18, cp, marker="s", s=40, color=INK2, zorder=5)
for a, t, yl in [(ax[0], "(a) Contribution (tokens)", "Tokens"), (ax[1], "(b) Giving share $\\pi=\\theta c/W$", "Share of full income")]:
    a.set_xticks(range(3))
    a.set_xticklabels([p_[1] for p_ in pos], fontsize=9)
    a.set_title(t, fontsize=10, loc="left")
    a.set_ylabel(yl)
    a.grid(axis="x", visible=False)
ax[0].set_ylim(0, 13.5)
ax[0].legend(loc="upper left", fontsize=8)
save(fig, "fig_ch3_positions.png")

# ---- 3. The (D1, D2) plane --------------------------------------------------------------------
J4 = read_json("04_h7.json")["fractional_logit"]
d1, d2, s1, s2, rho = J4["D1"], J4["D2"], J4["se_D1"], J4["se_D2"], J4["corr"]
g1 = lambda l: np.log((1 + 1.5 * l) / (1 + l))
g2 = lambda l: np.log((2 + l) / (1 + l))
lam = np.concatenate([np.linspace(0, 5, 400), np.logspace(0.7, 4, 200)])
fig, ax = plt.subplots(figsize=(5.6, 4.6))
curve = np.column_stack([-g1(lam), -g2(lam)])
ax.add_patch(Polygon(np.vstack([[0, 0], curve, [0, 0]]), closed=True, color=C1, alpha=.18, lw=0, label="Attainable for $\\sigma\\in[0,1)$"))
ax.add_patch(Polygon(np.array([[0, 0], [0, .9], [.5, .9], [.5, 0]]), closed=True, color=C1, alpha=.08, lw=0, label="Attainable for $\\sigma>1$"))
ax.plot(curve[:, 0], curve[:, 1], color=C1, lw=1.2)
for lv, ls in [(0, "-"), (0.25, "--"), (1, "-."), (2, ":")]:
    t = np.linspace(-1, 1.3, 50)
    ax.plot(t * g1(lv), t * g2(lv), color=INK2, lw=.8, ls=ls)
    ax.annotate("$\\lambda=%g$" % lv, (-g1(lv), -g2(lv)), xytext=(-g1(lv) - .085, -g2(lv) - .045), fontsize=8, color=INK2)
V = np.array([[s1 ** 2, rho * s1 * s2], [rho * s1 * s2, s2 ** 2]])
w, v = np.linalg.eigh(V)
ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
k = np.sqrt(chi2.ppf(.95, 2))
ax.add_patch(Ellipse((d1, d2), 2 * k * np.sqrt(w[1]), 2 * k * np.sqrt(w[0]), angle=ang, fill=False, edgecolor=C2, lw=1.6))
ax.scatter([d1], [d2], color=C2, s=40, zorder=6, label="Estimate, 95% region")
ax.scatter([0], [-LOG2], marker="D", color="white", edgecolor=INK, s=40, zorder=6, label="Leontief $(\\sigma,\\lambda)=(0,0)$")
ax.scatter([0], [0], marker="s", color=INK2, s=40, zorder=6, label="Cobb–Douglas $\\sigma=1$")
ax.axhline(0, color=INK2, lw=.6)
ax.axvline(0, color=INK2, lw=.6)
ax.set_xlim(-.5, .5)
ax.set_ylim(-.85, .6)
ax.set_xlabel("$D_1=\\ell^C-\\ell^K$ (centre vs regular)")
ax.set_ylabel("$D_2=\\ell^L-\\ell^K$ (leaf vs regular)")
ax.legend(loc="upper left", fontsize=7.5)
save(fig, "fig_ch3_Dplane.png")

# ---- 4. Predicted differences as functions of sigma ------------------------------------------
e, b = 15.0, 1.5
cK_obs = GC["regular"].mean()
TH, LA = dict(K=.5, C=.5, L=.25), dict(K=2., C=2.5, L=1.5)
price = lambda p_, l_: TH[p_] / (1 + l_ * (LA[p_] - 1))

def eq_star(piC, piL):
    Ds = (3 - b) * (2 - b) - piC * b * b * 2 * piL
    cC = piC * e * (3 * (2 - b) + 2 * b * 2 * piL) / Ds
    cL = piL * e * (2 * (3 - b) + 3 * piC * b) / Ds
    if Ds <= 0 or cL >= e:
        cL = e
        cC = min(piC * (e + b / 3 * 2 * e) / (1 - b / 3), e)
    return cC, cL

piK = cK_obs * (3 - b) / (3 * e + 2 * b * cK_obs)
oK = piK / (1 - piK)
sig = np.linspace(0, 1.5, 61)
obs = {"LmC": GC["periphery"] - GC["center"], "LmK": GC["periphery"] - GC["regular"], "CmK": GC["center"] - GC["regular"]}
fig, ax = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
for j, (key, tt) in enumerate([("LmC", "(a) Leaf $-$ centre"), ("LmK", "(b) Leaf $-$ regular"), ("CmK", "(c) Centre $-$ regular")]):
    for lv, col, ls in [(0, C1, "-"), (0.25, C2, "--"), (1, C3, "-."), (2, C4, ":")]:
        ys = []
        for s in sig:
            eta = oK / price("K", lv) ** (1 - s)
            o = lambda p_: eta * price(p_, lv) ** (1 - s)
            cC, cL = eq_star(o("C") / (1 + o("C")), o("L") / (1 + o("L")))
            ys.append({"LmC": cL - cC, "LmK": cL - cK_obs, "CmK": cC - cK_obs}[key])
        ax[j].plot(sig, ys, color=col, ls=ls, label="$\\lambda=%g$" % lv)
    v_ = obs[key].dropna()
    m, se = v_.mean(), v_.std(ddof=1) / np.sqrt(len(v_))
    ax[j].axhspan(m - 1.645 * se, m + 1.645 * se, color=INK2, alpha=.15, lw=0)
    ax[j].axhline(m, color=INK, lw=1, ls=":")
    ax[j].axhline(0, color=INK2, lw=.6)
    ax[j].set_title(tt, fontsize=10, loc="left")
    ax[j].set_xlabel("Elasticity of substitution $\\sigma$")
ax[0].set_ylabel("Predicted difference (tokens)")
ax[0].legend(fontsize=8, loc="upper left")
ax[0].set_ylim(-2, 9)
save(fig, "fig_ch3_predictions.png")

# ---- 5. H5 threshold ------------------------------------------------------------------------
S = D[(D["treatment"] == "star") & (D["adv_dec"] == 0)]
Cc = S[S["pos"] == "center"][["gid", "round_number", "pid", "contribution"]].rename(columns={"pid": "pc", "contribution": "cC"})
Ll = S[S["pos"] == "periphery"][["gid", "round_number", "pid", "contribution"]].rename(columns={"pid": "pl", "contribution": "cL"})
Pp = Cc.merge(Ll, on=["gid", "round_number"])
QQ = Q.set_index("pid")
Pp["x"] = QQ.loc[Pp["pc"], "lo_regular"].values - QQ.loc[Pp["pl"], "lo_regular"].values
Pp["y"] = Pp["cC"] - Pp["cL"]
Pp = Pp.dropna(subset=["x"])
Pp["bin"] = pd.qcut(Pp["x"], 12)
B = Pp.groupby("bin", observed=True).agg(x=("x", "mean"), y=("y", "mean"), n=("y", "size"), sd=("y", "std"))
J8 = read_json("08_h5.json")
fig, ax = plt.subplots(figsize=(5.6, 4.0))
ax.errorbar(B["x"], B["y"], 1.96 * B["sd"] / np.sqrt(B["n"]), fmt="o", color=C1, ms=5, capsize=2, lw=1, label="Binned means (12 quantiles)")
xx = np.linspace(-2, 2, 50)
ax.plot(xx, J8["ols"]["lo_regular"]["intercept"] + J8["ols"]["lo_regular"]["slope"] * xx, color=INK2, lw=1.2, label="OLS")
ax.plot(xx, J8["oriv"]["intercept"] + J8["oriv"]["slope"] * xx, color=C2, lw=1.6, ls="--", label="ORIV")
ax.axvline(0, color=INK, lw=.9, ls=":")
ax.axvline(LOG2, color=INK2, lw=.9, ls="-.")
ax.axhline(0, color=INK2, lw=.6)
ax.annotate("$\\log T=0$\n(Leontief, $\\lambda=0$)", (-0.04, -6.3), fontsize=8, color=INK, ha="right")
ax.annotate("$\\log T=\\log 2$\n(Cobb–Douglas)", (LOG2 + .03, -6.3), fontsize=8, color=INK2)
ax.set_xlim(-2, 2)
ax.set_ylim(-7, 7)
ax.set_xlabel("Relative revealed intensity $\\log(\\hat\\eta_C/\\hat\\eta_L)$")
ax.set_ylabel("$c_C-c_L$ (tokens)")
ax.legend(loc="upper left", fontsize=8)
save(fig, "fig_ch3_threshold.png")

# ---- 6. Profile likelihoods -----------------------------------------------------------------
pr = pd.read_csv(config.RESULTS / "05_profile.csv")
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.5))
for sp, col, lab in [("A", C1, "Model of Chapter 2"), ("B", C2, "With centre shift $\\xi$")]:
    a = pr[(pr["kind"] == "sigma|lam=0") & (pr["spec"] == sp)].sort_values("value")
    ax[0].plot(a["value"], a["deviance"], color=col, marker="o", ms=3, label=lab)
    a = pr[(pr["kind"] == "lam|sigma=0") & (pr["spec"] == sp)].sort_values("value")
    ax[1].plot(a["value"], a["deviance"], color=col, marker="o", ms=3, label=lab)
ax[0].axhline(chi2.ppf(.95, 1), color=INK2, ls=":", lw=1)
ax[1].axhline(chi2.ppf(.90, 1), color=INK2, ls=":", lw=1)
ax[0].set_xlabel("$\\sigma$ (with $\\lambda=0$)")
ax[0].set_ylabel("Deviance (twice the drop in log-likelihood)")
ax[0].set_title("(a) Elasticity of substitution", fontsize=10, loc="left")
ax[0].set_ylim(0, 40)
ax[0].legend(fontsize=8)
ax[1].set_xscale("log")
ax[1].set_xlabel("$\\lambda$ (with $\\sigma=0$)")
ax[1].set_title("(b) Impact weight", fontsize=10, loc="left")
ax[1].set_ylim(0, 40)
save(fig, "fig_ch3_profile.png")

# ---- 7. Extensions (new analyses) -------------------------------------------------------------
have = [os.path.exists(config.RESULTS / f) for f in ("21_logit_choice.json", "25_power_grid.csv", "20_centre_shift_by_order.json")]
if all(have):
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4))
    J21 = pd.DataFrame(read_json("21_logit_choice.json")["profile"])
    J21["dev"] = 2 * (J21["loglik"].max() - J21["loglik"])
    ax[0].plot(J21["sigma"], J21["dev"], color=C1, marker="o", ms=4)
    ax[0].axhline(chi2.ppf(.95, 1), color=INK2, ls=":", lw=1)
    ax[0].set_xlabel("$\\sigma$")
    ax[0].set_ylabel("Deviance (twice the drop in log-likelihood)")
    ax[0].set_title("(a) Logit-choice model: profile", fontsize=10, loc="left")
    ax[0].set_yscale("symlog", linthresh=5)
    ax[0].set_ylim(0, 1000)
    grid = pd.read_csv(config.RESULTS / "25_power_grid.csv")
    for lv, col, ls in [(0.0, C1, "-"), (0.25, C2, "--"), (1.0, C3, "-.")]:
        a = grid[grid["lam"] == lv]
        ax[1].plot(a["sigma"], a["power_reject_corner"], color=col, ls=ls, marker="o", ms=3, label="$\\lambda=%g$" % lv)
    ax[1].axhline(.8, color=INK2, ls=":", lw=1)
    ax[1].axhline(.05, color=INK2, ls=":", lw=.8)
    ax[1].set_xlabel("True $\\sigma$")
    ax[1].set_ylabel("P(reject Leontief corner)")
    ax[1].set_title("(b) Simulated power", fontsize=10, loc="left")
    ax[1].set_ylim(0, 1.02)
    ax[1].legend(fontsize=8, loc="center right")
    J20 = read_json("20_centre_shift_by_order.json")["estimates"]
    vals = [J20[k]["value"] for k in ("psi1", "psi2", "psi3")]
    ses = [J20[k]["se"] for k in ("psi1", "psi2", "psi3")]
    ax[2].bar(range(3), vals, width=.55, color=C2, edgecolor="white", linewidth=2)
    ax[2].errorbar(range(3), vals, 1.96 * np.array(ses), fmt="none", color=INK, capsize=3, lw=1)
    ax[2].axhline(0, color=INK2, lw=.6)
    ax[2].set_xticks(range(3))
    ax[2].set_xticklabels(["Star first", "Star second", "Star third"], fontsize=9)
    ax[2].set_ylabel("Centre shift $\\xi$ (log odds)")
    ax[2].set_title("(c) Centre surplus by experience", fontsize=10, loc="left")
    ax[2].grid(axis="x", visible=False)
    save(fig, "fig_ch3_extensions.png")
print("figures:", sorted(os.listdir(OUT)))
