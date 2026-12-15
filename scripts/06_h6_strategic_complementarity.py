"""
06_h6_strategic_complementarity.py -- STEP 6: hypothesis H6 (best responses rise with neighbours' giving).

THE IDEA: in the model, when my neighbours give more, my full income rises
(I enjoy more of the public good), and I give part of that extra income away.
So my contribution should rise with theirs ("strategic complements"), with slope
pi * beta / (d - beta).

In a repeated game we test this with what a participant OBSERVED in the previous
round: the average contribution of her neighbours (she learns its total after
each round). Two estimators bracket the true slope: participant fixed effects
(biased downwards in short panels) and pooled OLS (biased upwards).

Also reported (exploratory): asymmetric reactions; whether the leaf reacts to
the centre (whom she observes) rather than to the other leaf (whom she cannot
observe); and an instrumental-variable estimate of the simultaneous response.

OUTPUT  outputs/logs/06_h6_strategic_complementarity.txt, outputs/results/06_h6.json
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.sandbox.regression.gmm import IV2SLS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json, wild_boot_p

warnings.filterwarnings("ignore")
D, Q = load()
log = Log("06_h6_strategic_complementarity.txt")
R = {}

# Rounds 2-18 with a valid previous round (no advanced decision now or before)
X = D[(D["round_number"] > 1) & (D["adv_dec"] == 0) & (D["own_lag_adv"] == 0)].copy()
Xb = X[X["lag_same_block"] == 1]            # previous round in the same block (same network)

# --- Main estimates -----------------------------------------------------------
for name, d in [("within_block", Xb), ("all_rounds", X)]:
    fe = smf.ols("contribution ~ lag_nbr_mean + leaf + centre + cyc + C(block_index) + block_round + C(pid)", d).fit(
        cov_type="cluster", cov_kwds={"groups": d["gid"]})
    po = smf.ols("contribution ~ lag_nbr_mean + leaf + centre + cyc + C(block_index) + block_round + C(session_code)", d).fit(
        cov_type="cluster", cov_kwds={"groups": d["gid"]})
    lo = smf.ols("contribution ~ lag_nbr_mean + lag_own + leaf + centre + cyc + C(block_index) + block_round + C(session_code)", d).fit(
        cov_type="cluster", cov_kwds={"groups": d["gid"]})
    R[name] = dict(fixed_effects=fe.params["lag_nbr_mean"], fe_se=fe.bse["lag_nbr_mean"], fe_p=fe.pvalues["lag_nbr_mean"],
                   pooled=po.params["lag_nbr_mean"], pooled_se=po.bse["lag_nbr_mean"],
                   with_own_lag=lo.params["lag_nbr_mean"], with_own_lag_se=lo.bse["lag_nbr_mean"], n=int(len(d)))
    log("%s: fixed effects %.3f (s.e. %.3f, p %.2g); pooled %.3f (s.e. %.3f); controlling for own lag %.3f (s.e. %.3f)"
        % (name, fe.params["lag_nbr_mean"], fe.bse["lag_nbr_mean"], fe.pvalues["lag_nbr_mean"], po.params["lag_nbr_mean"],
           po.bse["lag_nbr_mean"], lo.params["lag_nbr_mean"], lo.bse["lag_nbr_mean"]))
R["wild_bootstrap_p"], _ = wild_boot_p("contribution ~ lag_nbr_mean + leaf + centre + cyc + C(block_index) + block_round + C(session_code)",
                                       Xb, "lag_nbr_mean")
log("Wild cluster bootstrap p = %.4f" % R["wild_bootstrap_p"])

# --- Slopes by position, and the slope the Leontief model predicts ---------------
Xp = Xb.copy()
for p in ["regular", "center", "periphery"]:
    Xp["s_" + p] = Xp["lag_nbr_mean"] * (Xp["pos3"] == p)
fe = smf.ols("contribution ~ s_regular + s_center + s_periphery + leaf + centre + cyc + C(block_index) + block_round + C(pid)", Xp).fit(
    cov_type="cluster", cov_kwds={"groups": Xp["gid"]})
R["by_position"] = {p: dict(coef=fe.params["s_" + p], se=fe.bse["s_" + p]) for p in ["regular", "center", "periphery"]}
# Leontief best response c = W / (theta + kappa_i): slope on the neighbours' AVERAGE is (beta/d)(d-1)/(theta + kappa_i)
kappa = 1 / Q.set_index("pid")["eta_leontief"].replace(0, np.nan)
R["predicted_slope_leontief"] = {p: float(((1.5 / d_) * (d_ - 1) / (th + kappa)).mean())
                                 for p, (d_, th) in {"regular": (3, .5), "center": (3, .5), "periphery": (2, .25)}.items()}
R["kappa_median"] = float(kappa.median())
log("Slopes by position:", {p: "%.3f (%.3f)" % (v["coef"], v["se"]) for p, v in R["by_position"].items()},
    "| predicted at the Leontief corner:", {k: round(v, 3) for k, v in R["predicted_slope_leontief"].items()})

# --- Asymmetric reaction (exploratory) -------------------------------------------
Xa = Xb.copy()
Xa["dev"] = Xa["lag_nbr_mean"] - Xa["lag_own"]               # did neighbours give more or less than me?
Xa["dev_up"], Xa["dev_down"] = Xa["dev"].clip(lower=0), Xa["dev"].clip(upper=0)
Xa["change"] = Xa["contribution"] - Xa["lag_own"]
ma = smf.ols("change ~ dev_up + dev_down + leaf + centre + cyc + C(block_index) + block_round + C(session_code)", Xa).fit(
    cov_type="cluster", cov_kwds={"groups": Xa["gid"]})
R["asymmetry"] = dict(up=ma.params["dev_up"], down=ma.params["dev_down"], p_equal=float(ma.t_test("dev_up = dev_down").pvalue))
log("Asymmetry: neighbours gave more -> %.3f per token; neighbours gave less -> %.3f per token; equality p %.2g"
    % (ma.params["dev_up"], ma.params["dev_down"], R["asymmetry"]["p_equal"]))

# --- Does the leaf react to whom she can observe? (exploratory) -------------------
# A leaf learns only the centre's contribution. Compare her reaction to the centre
# of the previous round (observed) with her reaction to the third player (not observed).
St = D[D["treatment"] == "star"][["gid", "round_number", "block_index", "block_round", "pid", "pos", "contribution", "adv_dec"]]
prev = St.copy()
prev["round_number"] += 1                                     # shift: last round's values now sit on this round
prev_c = prev[prev["pos"] == "center"][["gid", "round_number", "pid", "contribution"]].rename(columns={"pid": "pid_centre_prev", "contribution": "centre_prev"})
leaf_now = St[(St["pos"] == "periphery") & (St["adv_dec"] == 0)].merge(prev_c, on=["gid", "round_number"])
leaf_now = leaf_now[leaf_now["pid"] != leaf_now["pid_centre_prev"]]          # she was a leaf last round too
third = prev[["gid", "round_number", "pid", "contribution"]].rename(columns={"pid": "pid3", "contribution": "unobserved_prev"})
leaf_now = leaf_now.merge(third, on=["gid", "round_number"])
leaf_now = leaf_now[(leaf_now["pid3"] != leaf_now["pid"]) & (leaf_now["pid3"] != leaf_now["pid_centre_prev"]) & (leaf_now["block_round"] > 1)]
mi = smf.ols("contribution ~ centre_prev + unobserved_prev + C(block_index) + block_round + C(pid)", leaf_now).fit(
    cov_type="cluster", cov_kwds={"groups": leaf_now["gid"]})
R["observation"] = dict(observed_centre=mi.params["centre_prev"], p_observed=mi.pvalues["centre_prev"],
                        unobserved_leaf=mi.params["unobserved_prev"], p_unobserved=mi.pvalues["unobserved_prev"],
                        p_difference=float(mi.t_test("centre_prev = unobserved_prev").pvalue), n=int(len(leaf_now)))
log("Leaf reacts to the observed centre %.3f (p %.3f) and to the unobserved leaf %.3f (p %.3f); difference p %.3f"
    % (mi.params["centre_prev"], mi.pvalues["centre_prev"], mi.params["unobserved_prev"], mi.pvalues["unobserved_prev"], R["observation"]["p_difference"]))

# --- Simultaneous response by instrumental variables (exploratory) ----------------
# Neighbours' elicited intensity moves their contributions but (in the model) does
# not enter my utility directly, so it can serve as an instrument.
pid_of = D.drop_duplicates("pid").set_index(["gid", "id_in_group"])["pid"]
QQ = Q.set_index("pid")
def neighbour_average(row, col):
    ids = ([int(k) for k in (row["neighbor1_id"], row["neighbor2_id"]) if not pd.isna(k)]
           if not pd.isna(row["neighbor1_id"]) else [k for k in (1, 2, 3) if k != row["id_in_group"]])
    vals = [QQ.loc[pid_of[(row["gid"], k)], col] for k in ids]
    vals = [v for v in vals if not pd.isna(v)]
    return np.mean(vals) if vals else np.nan
Z = D[D["adv_dec"] == 0].copy()
Z["nb_comp"] = Z.apply(lambda r: neighbour_average(r, "comp3"), axis=1)
Z["nb_dict"] = Z.apply(lambda r: neighbour_average(r, "dict_share"), axis=1)
Z = Z.merge(Q[["pid", "comp3", "dict_share"]], on="pid").dropna(subset=["nb_comp", "nb_dict", "comp3", "dict_share"])
first_stage = smf.ols("nbr_mean ~ nb_comp + nb_dict + comp3 + dict_share + leaf + centre + cyc + C(block_index) + block_round + C(session_code)", Z).fit(
    cov_type="cluster", cov_kwds={"groups": Z["gid"]})
F = float(first_stage.wald_test("nb_comp = 0, nb_dict = 0", scalar=True).statistic)
exog = pd.concat([Z[["comp3", "dict_share", "leaf", "centre", "cyc", "block_round"]].astype(float),
                  pd.DataFrame({"b2": (Z["block_index"] == 2) * 1.0, "b3": (Z["block_index"] == 3) * 1.0}, index=Z.index),
                  pd.get_dummies(Z["session_code"], drop_first=True).astype(float)], axis=1)
exog = sm.add_constant(exog)
iv = IV2SLS(Z["contribution"].astype(float), exog.join(Z[["nbr_mean"]].astype(float)), exog.join(Z[["nb_comp", "nb_dict"]].astype(float))).fit()
R["iv"] = dict(coef=float(iv.params["nbr_mean"]), se=float(iv.bse["nbr_mean"]), first_stage_F=F)
log("IV: simultaneous response %.3f (s.e. %.3f); first-stage F = %.2f (instruments are weak if F < 10)" % (R["iv"]["coef"], R["iv"]["se"], F))
save_json(R, "06_h6.json")
log.save()
