"""
30_paper_tables_figures.py -- STEP 30: extra numbers and a figure for the working paper (JMP).

The working paper "Prosocial Giving in Networks: Theory and Experimental Evidence"
reports a few statistics that the thesis chapter does not, and one figure:

  (a) the elasticity of contributions with respect to the price of giving, from a
      Poisson pseudo-maximum-likelihood regression with participant fixed effects
      (about -1 under Cobb-Douglas preferences, close to 0 under Leontief);
  (b) the "Leontief proportion": private consumption per token given, X / c,
      compared across positions (the Leontief model holds it fixed);
  (c) the rank correlation between the share donated to charity and the giving
      share in the game;
  (d) a power table for TWO-SIDED 5% group-level tests against differences that
      the model predicts (with a common intensity calibrated to the observed
      regular contribution), plus minimum detectable effects;
  (e) Figure "fig_centre_role.png": (a) the centre's structural shift by the
      position of the Star block (step 20); (b) norm transmission: a participant's
      contribution as centre against the centre contribution she watched as a leaf.

OUTPUT  outputs/logs/30_paper_tables_figures.txt, outputs/results/30_paper.json,
        outputs/figures/fig_centre_role.png
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.common import load, Log, save_json, read_json, signflip, group_table

warnings.filterwarnings("ignore")
D, Q = load()
log = Log("30_paper_tables_figures.txt")
R = {}
R0 = D[D["adv_dec"] == 0].copy()

# --- (a) Price elasticity of contributions (PPML, participant fixed effects) --------------
R0["log_theta"], R0["log_W"] = np.log(R0["theta"]), np.log(R0["W"])
pp = smf.glm("contribution ~ log_theta + log_W + C(block_index) + block_round + C(pid)", R0,
             family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": R0["gid"]})
R["ppml"] = dict(price=pp.params["log_theta"], se_price=pp.bse["log_theta"], income=pp.params["log_W"], se_income=pp.bse["log_W"])
log("(a) PPML: elasticity w.r.t. the price of giving %.3f (s.e. %.3f); w.r.t. full income %.3f (s.e. %.3f)"
    % (pp.params["log_theta"], pp.bse["log_theta"], pp.params["log_W"], pp.bse["log_W"]))

# --- (b) Leontief proportion X / c by position ---------------------------------------------
agg = R0.groupby(["gid", "pid", "pos3"]).agg(c=("contribution", "sum"), X=("X", "sum")).reset_index()
agg = agg[agg["c"] > 0]
agg["lk"] = np.log(agg["X"] / agg["c"])                       # log private consumption per token given
P = agg.pivot_table(index=["gid", "pid"], columns="pos3", values="lk").reset_index()
for pos in ["periphery", "center"]:
    d = (P[pos] - P["regular"]).groupby(P["gid"]).mean().dropna()
    m, p = signflip(d.values)
    R["proportion_" + pos] = dict(log_diff=m, pct=float(np.exp(m) - 1), p=p)
    log("(b) X/c at %s relative to a regular member: %+.1f%% (randomization p %.3f)" % (pos, 100 * (np.exp(m) - 1), p))

# --- (c) Donation share and game share -----------------------------------------------------
x = Q[Q["svy_invalid"] == 0][["dict_share", "sh_regular"]].dropna()
rho, p = stats.spearmanr(x["dict_share"], x["sh_regular"])
R["donation_game_spearman"] = dict(rho=rho, p=p, n=len(x))
log("(c) Spearman correlation of donation share and regular giving share: %.3f (p %.3f, n = %d)" % (rho, p, len(x)))

# --- (d) Power table (two-sided 5%) ---------------------------------------------------------
e, b = 15.0, 1.5
TH, LA = dict(K=.5, C=.5, L=.25), dict(K=2., C=2.5, L=1.5)
price = lambda pos, lam: TH[pos] / (1 + lam * (LA[pos] - 1))

def eq_star(piC, piL):
    Ds = (3 - b) * (2 - b) - piC * b * b * 2 * piL
    cC = piC * e * (3 * (2 - b) + 2 * b * 2 * piL) / Ds
    cL = piL * e * (2 * (3 - b) + 3 * piC * b) / Ds
    if Ds <= 0 or cL >= e:
        cL = e
        cC = min(piC * (e + b / 3 * 2 * e) / (1 - b / 3), e)
    return cC, cL

GC = group_table(D, "contribution")
cK = GC["regular"].mean()
piK = cK * (3 - b) / (3 * e + 2 * b * cK)
oK = piK / (1 - piK)
G = D.groupby(["gid", "round_number", "treatment"])["X"].sum().reset_index()
G["nSE"] = (G["X"] - 45) / 22.5
GT = G.pivot_table(index="gid", columns="treatment", values="nSE")
sds = {"LmC": (GC["periphery"] - GC["center"]).std(ddof=1), "LmK": (GC["periphery"] - GC["regular"]).std(ddof=1),
       "CmK": (GC["center"] - GC["regular"]).std(ddof=1), "dSE": (GT["star"] - (GT["control"] + GT["cycle"]) / 2).std(ddof=1)}
nG = len(GC)
z = stats.norm.ppf(0.975)
rows = []
for sig, lam in [(0.10, 0), (0.25, 0), (0.50, 0), (1.00, 0), (0.10, 0.25), (0.10, 1.0)]:
    eta = oK / price("K", lam) ** (1 - sig)
    o = lambda pos: eta * price(pos, lam) ** (1 - sig)
    pC, pL = o("C") / (1 + o("C")), o("L") / (1 + o("L"))
    cC, cL = eq_star(pC, pL)
    X = (e - cC + 0.5 * (cC + 2 * cL)) + 2 * (e - cL + 0.75 * (cL + cC))
    dSE = (X - 45) / 22.5 - ((3 * (e - cK + 1.5 * cK)) - 45) / 22.5
    pred = dict(LmC=cL - cC, LmK=cL - cK, CmK=cC - cK, dSE=dSE)
    row = dict(sigma=sig, lam=lam)
    for k, v in pred.items():
        se = sds[k] / np.sqrt(nG)
        row[k] = v
        row["pow_" + k] = float(stats.norm.sf(z - abs(v) / se) + stats.norm.cdf(-z - abs(v) / se))
    rows.append(row)
PT = pd.DataFrame(rows)
R["power_table"] = PT.to_dict("records")
R["sd_group"] = {k: float(v) for k, v in sds.items()}
R["mde80_two_sided"] = {k: float((z + stats.norm.ppf(0.8)) * v / np.sqrt(nG)) for k, v in sds.items()}
log("(d) Power table (two-sided 5%%, %d groups):" % nG)
log(PT.round(3).to_string())
log("    group-level s.d.:", {k: round(v, 3) for k, v in R["sd_group"].items()}, "| MDE (80%):", {k: round(v, 3) for k, v in R["mde80_two_sided"].items()})

# --- (e) Figure: the central role ------------------------------------------------------------
C1, C2, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "legend.frameon": False, "axes.axisbelow": True})
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
J20 = read_json("20_centre_shift_by_order.json")["estimates"]
vals = [J20[k]["value"] for k in ("psi1", "psi2", "psi3")]
ses = [J20[k]["se"] for k in ("psi1", "psi2", "psi3")]
ax[0].bar(range(3), vals, width=.55, color=C2, edgecolor="white", linewidth=2)
ax[0].errorbar(range(3), vals, 1.96 * np.array(ses), fmt="none", color=INK, capsize=3, lw=1)
ax[0].axhline(0, color=INK2, lw=.6)
ax[0].set_xticks(range(3))
ax[0].set_xticklabels(["Star first", "Star second", "Star third"])
ax[0].set_ylabel("Centre shift $\\psi$ (log odds)")
ax[0].set_title("(a) The centre's surplus grows with experience", fontsize=10, loc="left")
ax[0].grid(axis="x", visible=False)
# (b) norm transmission, binned
St = R0[R0["treatment"] == "star"].merge(Q[["pid", "c_regular"]], on="pid").sort_values(["pid", "round_number"])
centre_now = St[St["pos"] == "center"].set_index(["gid", "round_number"])["contribution"]
St["centre_now"] = [centre_now.get((g, r), np.nan) for g, r in zip(St["gid"], St["round_number"])]
obs = []
for pid, a in St.groupby("pid"):
    seen = []
    for _, r in a.iterrows():
        if r["pos"] == "center":
            if seen:
                obs.append(dict(c=r["contribution"] - r["c_regular"], seen=np.mean(seen)))
        else:
            seen.append(r["centre_now"])
O = pd.DataFrame(obs).dropna()
O["bin"] = pd.qcut(O["seen"], 6, duplicates="drop")
B = O.groupby("bin", observed=True).agg(x=("seen", "mean"), y=("c", "mean"), sd=("c", "std"), n=("c", "size"))
ax[1].errorbar(B["x"], B["y"], 1.96 * B["sd"] / np.sqrt(B["n"]), fmt="o", color=C1, ms=5, capsize=2, lw=1)
fit = np.polyfit(O["seen"], O["c"], 1)
xx = np.linspace(O["seen"].min(), O["seen"].max(), 50)
ax[1].plot(xx, fit[1] + fit[0] * xx, color=INK2, lw=1.2)
ax[1].axhline(0, color=INK2, lw=.6)
ax[1].set_xlabel("Mean centre contribution observed as a leaf (tokens)")
ax[1].set_ylabel("Own contribution as centre $-$\nown regular mean (tokens)")
ax[1].set_title("(b) Norm transmission by observation", fontsize=10, loc="left")
fig.tight_layout()
fig.savefig(config.FIGURES / "fig_centre_role.png", dpi=300)
plt.close(fig)
log("(e) Figure written: fig_centre_role.png (%d centre decisions with a previous leaf observation)" % len(O))
save_json(R, "30_paper.json")
log.save()
