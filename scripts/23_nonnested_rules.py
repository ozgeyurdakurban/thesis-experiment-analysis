"""
23_nonnested_rules.py -- STEP 23 (new): Leontief best response versus simple behavioural rules.

WHY: the structural estimates place participants at the Leontief corner. But a
Leontief agent's behaviour can look very similar to two simple rules that need
no preferences over a moral good at all:
  FIXED-TOKEN rule        : "I give my usual amount, whatever my position"
  CONDITIONAL COOPERATION : "I give a personal base amount plus a fraction of what
                             my neighbours gave last round" (Fischbacher, Gachter
                             and Fehr 2001; Fischbacher and Gachter 2010)
and to the Cobb-Douglas rule ("I give a fixed SHARE of my full income").
The four rules are compared by how well they PREDICT the Star block, using only
what each person did in the regular blocks (Control and Cycle):

  Leontief     c = W / (theta + 1/eta_i),  eta_i = sum(c) / sum(X) in regular blocks
               (two versions: W from the current round, as in equilibrium, and W
               from the previous round, as under adaptive expectations)
  Cobb-Douglas c = B_i * W / theta,        B_i = regular-block giving share
  Fixed token  c = person's regular-block average
  Cond. coop.  c = a_i + b * (neighbours' average last round), fitted on regular blocks

The models are not nested. They are compared with (i) a Diebold-Mariano-type test
on the difference in mean squared prediction error, clustered by group, and (ii)
the Clarke (2007) sign test: for how many people does model A predict better
than model B?

Rounds 2-6 of each block are used, so that every rule has a previous round.
OUTPUT  outputs/logs/23_nonnested_rules.txt, outputs/results/23_nonnested_rules.json
"""
import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json

warnings.filterwarnings("ignore")
D, Q = load()
D = D[D["adv_dec"] == 0].copy()   # analysis rule: only decisions entered by participants are analysed (69 recorded defaults are not choices)
log = Log("23_nonnested_rules.txt")
R = {}
E = 15.0
U = D[(D["adv_dec"] == 0) & (D["lag_same_block"] == 1)].copy()
reg = U[U["pos3"] == "regular"]
star = U[U["treatment"] == "star"].copy()

# --- Individual parameters from the regular blocks only ----------------------------
P = reg.groupby("pid").agg(c=("contribution", "sum"), X=("X", "sum"), W=("W", "sum"), cbar=("contribution", "mean"))
P["eta"] = P["c"] / P["X"]                       # Leontief intensity (contribution per unit of private consumption)
P["B"] = 0.5 * P["c"] / P["W"]                   # Cobb-Douglas giving share (theta = 0.5 in regular blocks)
cc = smf.ols("contribution ~ lag_nbr_mean + C(pid)", reg).fit()     # conditional cooperation: common slope, own intercepts
b_cc = cc.params["lag_nbr_mean"]
reg_res = reg.assign(a=reg["contribution"] - b_cc * reg["lag_nbr_mean"]).groupby("pid")["a"].mean()
P["a_cc"] = reg_res
star = star.merge(P[["eta", "B", "cbar", "a_cc"]], left_on="pid", right_index=True)
star = star[star["eta"] > 0]                      # people who never give in regular blocks are excluded for all rules

star["pred_leontief"] = np.minimum(star["W"] / (star["theta"] + 1 / star["eta"]), E)
star["pred_leontief_lag"] = np.minimum(star["W_lag"] / (star["theta"] + 1 / star["eta"]), E)
star["pred_cobb_douglas"] = np.minimum(star["B"] * star["W"] / star["theta"], E)
star["pred_fixed_token"] = star["cbar"]
star["pred_cond_coop"] = np.clip(star["a_cc"] + b_cc * star["lag_nbr_mean"], 0, E)
rules = ["leontief", "leontief_lag", "cobb_douglas", "fixed_token", "cond_coop"]
for r in rules:
    star["se_" + r] = (star["pred_" + r] - star["contribution"]) ** 2
R["n_people"], R["n_decisions"], R["cc_slope"] = int(star["pid"].nunique()), len(star), float(b_cc)
log("Star predictions for %d people, %d decisions (conditional-cooperation slope from regular blocks: %.3f)" % (R["n_people"], len(star), b_cc))

# --- Accuracy by position ------------------------------------------------------------------
R["by_position"] = {}
for pos in ["center", "periphery"]:
    a = star[star["pos"] == pos]
    R["by_position"][pos] = dict(observed=float(a["contribution"].mean()),
                                 **{f"mean_{r}": float(a["pred_" + r].mean()) for r in rules},
                                 **{f"rmse_{r}": float(np.sqrt(a["se_" + r].mean())) for r in rules})
    log("%-9s observed %.2f | " % (pos, a["contribution"].mean()) +
        " | ".join("%s %.2f (RMSE %.2f)" % (r, a["pred_" + r].mean(), np.sqrt(a["se_" + r].mean())) for r in rules))
# Leaf - centre difference predicted by each rule (H3's quantity)
pc = star.groupby(["gid", "pos"])[["contribution"] + ["pred_" + r for r in rules]].mean().unstack()
R["leaf_minus_centre"] = {k: float((pc[k]["periphery"] - pc[k]["center"]).mean()) for k in ["contribution"] + ["pred_" + r for r in rules]}
log("Leaf - centre (group average): observed %.3f | " % R["leaf_minus_centre"]["contribution"] +
    " | ".join("%s %.3f" % (r, R["leaf_minus_centre"]["pred_" + r]) for r in rules))

# --- Pairwise tests ---------------------------------------------------------------------------
person = star.groupby("pid")[["se_" + r for r in rules]].mean()
person["gid"] = star.groupby("pid")["gid"].first()
R["mse"] = {r: float(star["se_" + r].mean()) for r in rules}
log("Mean squared prediction error:", {r: round(v, 3) for r, v in R["mse"].items()})
R["pairwise"] = {}
for a, b in combinations(rules, 2):
    diff = person["se_" + a] - person["se_" + b]               # negative: model a predicts better
    gdiff = diff.groupby(person["gid"]).mean()                  # one value per group (Diebold-Mariano, clustered)
    t = stats.ttest_1samp(gdiff, 0)
    wins = int((diff < 0).sum())
    n = int((diff != 0).sum())
    clarke_p = float(stats.binomtest(wins, n, 0.5).pvalue)
    R["pairwise"][f"{a}_vs_{b}"] = dict(mse_diff=float(diff.mean()), t_group=float(t.statistic), p_group=float(t.pvalue),
                                        people_a_better=wins, n=n, clarke_p=clarke_p)
    log("%-27s MSE difference %+.3f (group t %.2f, p %.3f) | %s better for %d of %d people (Clarke sign test p %.3f)"
        % (f"{a} vs {b}", diff.mean(), t.statistic, t.pvalue, a, wins, n, clarke_p))
save_json(R, "23_nonnested_rules.json")
log.save()
