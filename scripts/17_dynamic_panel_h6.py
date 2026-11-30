"""
17_dynamic_panel_h6.py -- STEP 17 (new): a dynamic-panel estimate of strategic complementarity (H6).

WHY: step 6 estimated how a participant's contribution responds to what her
neighbours gave in the previous round. Two simple estimators bracket the truth:
  * pooled OLS ignores that some people are simply more generous than others;
    generous people tend to have generous neighbours' history in their own data,
    which biases the slope UPWARDS;
  * person fixed effects remove the "generous person" effect, but in short panels
    (6 rounds per block) they bias the slope DOWNWARDS (Nickell 1981), because
    de-meaning makes past and current errors correlated.
A dynamic panel model handles both problems. Write

    c_it = alpha_i + gamma * c_i,t-1 + beta * nbr_i,t-1 + round effects + e_it

  gamma : persistence (habit) in one's own giving
  beta  : short-run response to neighbours' average contribution last round
  beta / (1 - gamma) : the long-run response, which is what the model's
          best-response slope describes.

Taking first differences inside a block removes alpha_i:
    D c_it = gamma * D c_i,t-1 + beta * D nbr_i,t-1 + ... + D e_it.
D c_i,t-1 is correlated with D e_it, but values from two or more rounds back
(c_i,t-2, nbr_i,t-2, ...) are not, if the errors are not serially correlated,
so they can be used as instruments:
  * Anderson and Hsiao (1981): instruments c_t-2 and nbr_t-2 (exactly identified);
  * Arellano and Bond (1991) type: instruments from t-2 AND t-3 (over-identified,
    so Hansen's J test can check the instruments).
The Arellano-Bond AR(2) check asks whether the differenced residuals are
correlated two rounds apart (they should not be).

Only rounds inside the same block (same network) are used.
OUTPUT  outputs/logs/17_dynamic_panel_h6.txt, outputs/results/17_dynamic_panel.json
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json, iv2sls_cluster

warnings.filterwarnings("ignore")
D, Q = load()
log = Log("17_dynamic_panel_h6.txt")
R = {}

# --- Build lags inside each person's block ----------------------------------------
P = D.sort_values(["pid", "round_number"]).copy()
g = P.groupby(["pid", "block_index"])
for k in (1, 2, 3, 4):
    P[f"c_l{k}"] = g["contribution"].shift(k)              # own contribution k rounds ago
    P[f"n_l{k}"] = g["nbr_mean"].shift(k)                   # neighbours' average k rounds ago
    P[f"adv_l{k}"] = g["adv_dec"].shift(k)
P["dc"] = P["contribution"] - P["c_l1"]                     # first differences
P["dc_l1"] = P["c_l1"] - P["c_l2"]
P["dn_l1"] = P["n_l1"] - P["n_l2"]
# keep decisions that were actually entered, now and in the lags used
clean = (P["adv_dec"] == 0) & (P["adv_l1"] == 0) & (P["adv_l2"] == 0)

# --- Benchmarks: static and dynamic OLS / fixed effects ------------------------------
B = P[clean & P["c_l1"].notna() & P["n_l1"].notna()].copy()
B["pb"] = B["pid"] + "_" + B["block_index"].astype(str)     # person x block fixed effect
fe_static = smf.ols("contribution ~ n_l1 + C(block_round) + C(pid) + leaf + centre + cyc + C(block_index)", B).fit(
    cov_type="cluster", cov_kwds={"groups": B["gid"]})
pooled_dyn = smf.ols("contribution ~ c_l1 + n_l1 + leaf + centre + cyc + C(block_index) + C(block_round) + C(session_code)", B).fit(
    cov_type="cluster", cov_kwds={"groups": B["gid"]})
fe_dyn = smf.ols("contribution ~ c_l1 + n_l1 + C(block_round) + C(pb)", B).fit(cov_type="cluster", cov_kwds={"groups": B["gid"]})
R["benchmarks"] = dict(fe_static=dict(beta=fe_static.params["n_l1"], se=fe_static.bse["n_l1"]),
                       pooled_dynamic=dict(gamma=pooled_dyn.params["c_l1"], beta=pooled_dyn.params["n_l1"], se_beta=pooled_dyn.bse["n_l1"]),
                       fe_dynamic=dict(gamma=fe_dyn.params["c_l1"], beta=fe_dyn.params["n_l1"], se_beta=fe_dyn.bse["n_l1"]))
log("Benchmarks: static FE beta %.3f (s.e. %.3f) | dynamic pooled: gamma %.3f, beta %.3f | dynamic FE (person x block): gamma %.3f, beta %.3f"
    % (fe_static.params["n_l1"], fe_static.bse["n_l1"], pooled_dyn.params["c_l1"], pooled_dyn.params["n_l1"],
       fe_dyn.params["c_l1"], fe_dyn.params["n_l1"]))
log("  (persistence gamma: pooled OLS is biased up, FE is biased down; the truth should lie between)")

def long_run(res):
    """Long-run response beta / (1 - gamma); its uncertainty comes from a group bootstrap below."""
    return res["coef"]["dn_l1"] / (1 - res["coef"]["dc_l1"])

def ah_like(data, instruments, label):
    """First-difference 2SLS with round and block dummies as exogenous regressors."""
    X_exog = pd.get_dummies(data[["block_round"]].astype(str), drop_first=True).astype(float)
    X_exog = X_exog.join(pd.get_dummies(data["block_index"].astype(str), prefix="b", drop_first=True).astype(float))
    X_exog.insert(0, "const", 1.0)
    res = iv2sls_cluster(data["dc"], X_exog, data[["dc_l1", "dn_l1"]], data[instruments], data["gid"])
    res["long_run"] = long_run(res)
    # group bootstrap for the long-run effect
    rng = np.random.default_rng(17)
    gids = data["gid"].unique()
    idx = {g_: np.where(data["gid"].values == g_)[0] for g_ in gids}
    Xall = np.column_stack([data[["dc_l1", "dn_l1"]].values, X_exog.values])
    Zall = np.column_stack([data[instruments].values, X_exog.values])
    yv = data["dc"].values
    lr = []
    for _ in range(499):
        rows = np.concatenate([idx[g_] for g_ in rng.choice(gids, len(gids))])
        Xb, Zb, yb = Xall[rows], Zall[rows], yv[rows]
        Pz = Zb @ np.linalg.pinv(Zb.T @ Zb) @ Zb.T @ Xb          # first-stage fitted values
        b = np.linalg.lstsq(Pz, yb, rcond=None)[0]                 # second stage (2SLS point estimate)
        lr.append(b[1] / (1 - b[0]))
    lr = np.array(lr)
    res["long_run_ci95"] = [float(np.percentile(lr, 2.5)), float(np.percentile(lr, 97.5))]
    log("%s (n = %d, %d groups): gamma %.3f (s.e. %.3f), beta %.3f (s.e. %.3f); long-run beta/(1-gamma) %.3f [95%% bootstrap %.3f, %.3f]; "
        "first-stage F %s; Hansen J %s"
        % (label, res["n"], res["clusters"], res["coef"]["dc_l1"], res["se"]["dc_l1"], res["coef"]["dn_l1"], res["se"]["dn_l1"],
           res["long_run"], *res["long_run_ci95"], [round(f, 1) for f in res["first_stage_F"]],
           "n/a (exactly identified)" if np.isnan(res["hansen_J"]) else "%.2f (p %.3f)" % (res["hansen_J"], res["hansen_p"])))
    return res

# --- Anderson-Hsiao -------------------------------------------------------------------
A = P[clean & P[["dc", "dc_l1", "dn_l1", "c_l2", "n_l2"]].notna().all(axis=1)].copy()
R["anderson_hsiao"] = ah_like(A, ["c_l2", "n_l2"], "Anderson-Hsiao (instruments t-2)")

# --- Arellano-Bond type (t-2 and t-3 instruments) ---------------------------------------
AB = P[clean & (P["adv_l3"] == 0) & P[["dc", "dc_l1", "dn_l1", "c_l2", "n_l2", "c_l3", "n_l3"]].notna().all(axis=1)].copy()
R["arellano_bond"] = ah_like(AB, ["c_l2", "n_l2", "c_l3", "n_l3"], "Arellano-Bond type (instruments t-2, t-3)")
R["anderson_hsiao_same_sample"] = ah_like(AB, ["c_l2", "n_l2"], "Anderson-Hsiao on the Arellano-Bond sample")

# --- AR(2) check on the differenced residuals ----------------------------------------------
r = R["anderson_hsiao"]
A["u"] = A["dc"] - r["coef"]["dc_l1"] * A["dc_l1"] - r["coef"]["dn_l1"] * A["dn_l1"]
A["u"] = A["u"] - A.groupby(["block_round", "block_index"])["u"].transform("mean")    # remove the time effects
A = A.sort_values(["pid", "round_number"])
A["u_l2"] = A.groupby(["pid", "block_index"])["u"].shift(2)
A["u_l1"] = A.groupby(["pid", "block_index"])["u"].shift(1)
for lag in ("u_l1", "u_l2"):
    a = A.dropna(subset=[lag])
    m = smf.ols(f"u ~ {lag}", a).fit(cov_type="cluster", cov_kwds={"groups": a["gid"]})
    R["ar_" + lag[-1]] = dict(corr=float(np.corrcoef(a["u"], a[lag])[0, 1]), p=float(m.pvalues[lag]))
log("Serial correlation of differenced residuals: AR(1) corr %.3f (p %.3g; expected negative), AR(2) corr %.3f (p %.3f; should be ~0)"
    % (R["ar_1"]["corr"], R["ar_1"]["p"], R["ar_2"]["corr"], R["ar_2"]["p"]))

# --- Comparison with the model's slope ---------------------------------------------------
kappa = 1 / Q.set_index("pid")["eta_leontief"].replace(0, np.nan)
R["leontief_slope_regular"] = float(((1.5 / 3) * 2 / (0.5 + kappa)).mean())
log("Model benchmark: Leontief best-response slope on neighbours' average (regular position) %.3f" % R["leontief_slope_regular"])
save_json(R, "17_dynamic_panel.json")
log.save()
