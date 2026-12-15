"""
09_network_and_efficiency.py -- STEP 9: research questions RQ1 and RQ3.
Does the network shape (Control, Cycle, Star) change (a) how much people give and
(b) how efficient the group outcome is?

SOCIAL EFFICIENCY (SE) of a group in one round = the sum of the three members'
payoffs. We normalize it so that
    0 = nobody contributes (the Nash outcome of selfish players; SE = 3e = 45)
    1 = everybody contributes everything (the first best; SE = 67.5 in every network)
    nSE = (SE - 45) / 22.5.
The model predicts: at the Leontief corner without an impact weight, all networks
are equally efficient (Ch. 2, Proposition gen_leontief(i)); at Cobb-Douglas the
Star is more efficient, because leaves face a cheaper price of giving.

ANALYSES
  * group-level comparisons of the three networks (randomization tests, TOST)
  * the same with period (block order) and group fixed effects
  * first block only: a BETWEEN-group comparison, free of order effects
  * the "efficiency wedge": in the Star, a token given by the centre benefits
    two neighbours, a token given by a leaf benefits one. How much efficiency
    would be gained if the same total were given by the centre first?
  * decision times and within-group dispersion (exploratory)

OUTPUT  outputs/logs/09_network_and_efficiency.txt, outputs/results/09_network.json
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json, signflip, tost

warnings.filterwarnings("ignore")
D, Q = load()
log = Log("09_network_and_efficiency.txt")
R = {}

# --- One row per group and round: total payoff (X) and total contribution ---------
# Analysis rule. Social efficiency is a property of three decisions, so it is computed on the group-rounds in
# which all three decisions were entered. Contribution levels use every entered decision ("total" = three times
# the mean entered contribution of the group-round, i.e. the group total of a group of three).
E_ = D[D["adv_dec"] == 0]
complete = D.groupby(["gid", "round_number"])["adv_dec"].transform("sum") == 0
DC = D[complete]
G = DC.groupby(["gid", "round_number", "treatment", "block_index", "session_code"]).agg(SE=("X", "sum")).reset_index()
GL = E_.groupby(["gid", "round_number", "treatment", "block_index", "session_code"]).agg(total=("contribution", "mean")).reset_index()
GL["total"] = 3 * GL["total"]
G = GL.merge(G, on=["gid", "round_number", "treatment", "block_index", "session_code"], how="left")
R["complete_group_rounds"] = dict(n=int(G["SE"].notna().sum()), groups=int(G.dropna(subset=["SE"])["gid"].nunique()))
G["nSE"] = (G["SE"] - 45) / 22.5
GT = G.pivot_table(index="gid", columns="treatment", values="nSE", aggfunc="mean").dropna()   # group x network (groups with complete rounds in every network)
GC = G.pivot_table(index="gid", columns="treatment", values="total", aggfunc="mean") / 3  # average contribution
R["nSE"] = GT.mean().to_dict()
fr = stats.friedmanchisquare(GT["control"], GT["cycle"], GT["star"])   # rank test across the three networks
R["friedman_p"] = float(fr.pvalue)

# Pairwise network comparisons (one value per group; randomization test and 90% CI)
for a, b in [("star", "control"), ("star", "cycle"), ("cycle", "control")]:
    m, p = signflip((GT[a] - GT[b]).values)
    _, lo, hi = tost((GT[a] - GT[b]).values, 0.05)
    R[f"nSE_{a}_{b}"] = dict(diff=m, p=p, ci90=[lo, hi])
regular = (GT["control"] + GT["cycle"]) / 2
m, p = signflip((GT["star"] - regular).values)
p_tost, lo, hi = tost((GT["star"] - regular).values, 0.05)       # equivalence within +-0.05 of the efficiency scale
R["nSE_star_regular"] = dict(diff=m, p=p, tost005=p_tost, ci90=[lo, hi])
log("Normalized SE:", {k: round(v, 3) for k, v in R["nSE"].items()}, "| Friedman p = %.3f" % fr.pvalue)
log("Star - regular nSE: %+.4f (p %.3f); TOST +-0.05 p = %.3f; 90%% CI [%.3f, %.3f]" % (m, p, p_tost, lo, hi))
for k in ["nSE_star_control", "nSE_star_cycle", "nSE_cycle_control"]:
    log(k, {kk: (round(v, 4) if not isinstance(v, list) else [round(x, 4) for x in v]) for kk, v in R[k].items()})

m, p = signflip((GC["star"] - (GC["control"] + GC["cycle"]) / 2).values)
R["level_star_reg"] = dict(diff=m, p=p)
log("Average contribution, Star - regular: %+.3f tokens (p %.3f)" % (m, p))

# --- With block-order and group fixed effects ---------------------------------------
GB = G.groupby(["gid", "treatment", "block_index", "session_code"]).agg(total=("total", "mean"), nSE=("nSE", "mean")).reset_index()
for outcome, key in [("total", "period_adj"), ("nSE", "period_adj_nSE")]:
    d_ = GB.dropna(subset=[outcome])
    mb = smf.ols(f'{outcome} ~ C(treatment, Treatment("control")) + C(block_index) + C(gid)', d_).fit(
        cov_type="cluster", cov_kwds={"groups": d_["gid"]})
    R[key] = {k: dict(coef=mb.params[k], se=mb.bse[k], p=mb.pvalues[k]) for k in mb.params.index if "treatment" in k}
    log("Network effect with block-order and group fixed effects (%s):" % outcome,
        {k.split(".")[-1]: "%.4f (s.e. %.4f, p %.3f)" % (v["coef"], v["se"], v["p"]) for k, v in R[key].items()})

# --- First block only: different groups saw different networks ----------------------
F = GB[GB["block_index"] == 1]
kw = stats.kruskal(*[x["total"].values for _, x in F.groupby("treatment")])
mf = smf.ols('total ~ C(treatment, Treatment("control")) + C(session_code)', F).fit(cov_type="HC1")
R["first_block"] = dict(means=F.groupby("treatment")["total"].mean().to_dict(), n=F.groupby("treatment").size().to_dict(),
                        kw_p=float(kw.pvalue),
                        session_FE={k.split(".")[-1]: dict(coef=mf.params[k], p=mf.pvalues[k]) for k in mf.params.index if "treatment" in k},
                        nSE=F.groupby("treatment")["nSE"].mean().to_dict(),
                        kw_nSE=float(stats.kruskal(*[x["nSE"].dropna().values for _, x in F.groupby("treatment")]).pvalue))
log("First block (between groups): group total by network", {k: round(v, 2) for k, v in R["first_block"]["means"].items()},
    "| Kruskal-Wallis p = %.3f" % kw.pvalue, "| nSE", {k: round(v, 3) for k, v in R["first_block"]["nSE"].items()})

# --- The positional efficiency wedge in the Star ------------------------------------
St = DC[DC["treatment"] == "star"].groupby(["gid", "round_number", "pos"])["contribution"].sum().unstack()
St["tot"] = St["center"] + St["periphery"]
share_centre = St["center"].sum() / St["tot"].sum()

def nse_of(cC, cL1, cL2):
    """Normalized SE of a Star group for given contributions (centre, leaf 1, leaf 2).
    Payoff = e - c_own + (beta/d) * (sum of contributions in one's closed neighbourhood)."""
    X = (15 - cC + 0.5 * (cC + cL1 + cL2)) + (15 - cL1 + 0.75 * (cL1 + cC)) + (15 - cL2 + 0.75 * (cL2 + cC))
    return (X - 45) / 22.5

observed, equal, centre_first = [], [], []
for _, r in St.iterrows():
    T = r["tot"]
    observed.append(nse_of(r["center"], r["periphery"] / 2, r["periphery"] / 2))
    equal.append(nse_of(T / 3, T / 3, T / 3))                 # same total, split equally
    c_ = min(T, 15)
    centre_first.append(nse_of(c_, (T - c_) / 2, (T - c_) / 2))  # same total, centre gives first
R["wedge"] = dict(centre_share=float(share_centre), nSE_obs=float(np.mean(observed)), nSE_equal=float(np.mean(equal)),
                  nSE_centre_first=float(np.mean(centre_first)))
log("Efficiency wedge: the centre gives %.3f of Star contributions; nSE observed %.3f, equal split %.3f, centre first %.3f"
    % (share_centre, np.mean(observed), np.mean(equal), np.mean(centre_first)))

# --- Decision times (exploratory) ----------------------------------------------------
T = D[D["adv_dec"] == 0].copy()
mt = smf.ols("ldur ~ cyc + leaf + centre + C(block_index) + block_round + C(pid)", T).fit(cov_type="cluster", cov_kwds={"groups": T["gid"]})
R["decision_time"] = {k: dict(pct=float(np.exp(mt.params[k]) - 1), p=mt.pvalues[k]) for k in ["cyc", "leaf", "centre"]}
log("Decision time relative to Control (exploratory):", {k: "%+.1f%% (p %.3g)" % (100 * v["pct"], v["p"]) for k, v in R["decision_time"].items()})

# --- Within-group dispersion of contributions ----------------------------------------
sdg = DC.groupby(["gid", "round_number", "treatment"])["contribution"].std().reset_index().pivot_table(
    index="gid", columns="treatment", values="contribution")
m, p = signflip((sdg["star"] - (sdg["control"] + sdg["cycle"]) / 2).values)
R["within_sd"] = dict(means=sdg.mean().to_dict(), star_minus_reg=m, p=p)
log("Within-group s.d. of contributions:", {k: round(v, 3) for k, v in sdg.mean().items()}, "| Star - regular %+.3f (p %.3f)" % (m, p))
save_json(R, "09_network.json")
log.save()
