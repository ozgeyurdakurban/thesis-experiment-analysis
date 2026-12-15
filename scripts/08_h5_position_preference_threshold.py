"""
08_h5_position_preference_threshold.py -- STEP 8: hypothesis H5 (position-preference threshold).

THE IDEA: in the star, the centre gives more than a leaf if and only if she is
"sufficiently more" prosocial: eta_C / eta_L > T(sigma, lambda), where
    T = 2^sigma * ((1 + 1.5*lambda) / (1 + 0.5*lambda))^(1 - sigma).
At Cobb-Douglas T = 2 (the centre needs twice the leaf's intensity, because
giving is twice as expensive for her); at the Leontief end without an impact
weight T = 1 (she gives more exactly when she is more prosocial).

HOW: every star round gives two (centre, leaf) pairs. Relative intensity is the
difference between the two people's revealed intensity as regular members,
Delta = l_K(centre person) - l_K(leaf person), which equals log(eta_C / eta_L)
whatever sigma and lambda are. We regress (c_centre - c_leaf) on Delta: the value
of Delta at which the predicted difference is zero estimates log T.

Measurement error in Delta would bias the slope towards zero; the ORIV method
(Gillen, Snowberg and Yariv 2019) instruments Delta computed from the Control
block with Delta computed from the Cycle block, and vice versa.

OUTPUT  outputs/logs/08_h5_threshold.txt, outputs/results/08_h5.json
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
from src.common import load, Log, save_json, signflip

warnings.filterwarnings("ignore")
D, Q = load()
D = D[D["adv_dec"] == 0].copy()   # analysis rule: only decisions entered by participants are analysed (69 recorded defaults are not choices)
log = Log("08_h5_threshold.txt")
R = {}

# --- Build centre-leaf pairs ----------------------------------------------------
S = D[(D["treatment"] == "star") & (D["adv_dec"] == 0)]
C = S[S["pos"] == "center"][["gid", "round_number", "pid", "contribution"]].rename(columns={"pid": "p_centre", "contribution": "c_centre"})
L = S[S["pos"] == "periphery"][["gid", "round_number", "pid", "contribution"]].rename(columns={"pid": "p_leaf", "contribution": "c_leaf"})
P = C.merge(L, on=["gid", "round_number"])
QQ = Q.set_index("pid")
for col in ["lo_regular", "lo_control", "lo_cycle", "comp3", "dict_lo"]:
    P["d_" + col] = QQ.loc[P["p_centre"], col].values - QQ.loc[P["p_leaf"], col].values   # relative intensity
    P["C_" + col] = QQ.loc[P["p_centre"], col].values                                       # centre's own level
P["diff"] = P["c_centre"] - P["c_leaf"]
P["centre_more"] = (P["c_centre"] > P["c_leaf"]) * 1.0
P["tie"] = (P["c_centre"] == P["c_leaf"]) * 1.0
R["pairs"] = dict(n=len(P), groups=int(P["gid"].nunique()), centre_more=float(P["centre_more"].mean()), tie=float(P["tie"].mean()))
log("Pairs: %d in %d groups; centre gives more in %.1f%%, the same in %.1f%%" % (len(P), P["gid"].nunique(), 100 * P["centre_more"].mean(), 100 * P["tie"].mean()))

def zero_crossing(model):
    """Value of Delta where a + b*Delta = 0, with a delta-method standard error."""
    a, b = model.params["Intercept"], model.params["x"]
    V = model.cov_params().loc[["Intercept", "x"], ["Intercept", "x"]].values
    grad = np.array([-1 / b, a / b ** 2])
    return float(-a / b), float(np.sqrt(grad @ V @ grad))

# --- OLS and logit with each measure of relative intensity ------------------------
R["ols"] = {}
for col in ["lo_regular", "comp3", "dict_lo"]:
    d = P.dropna(subset=["d_" + col]).copy()
    d["x"] = d["d_" + col]
    m = smf.ols("diff ~ x", d).fit(cov_type="cluster", cov_kwds={"groups": d["gid"]})
    t, t_se = zero_crossing(m)
    lg = smf.logit("centre_more ~ x", d[d["tie"] == 0]).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d[d["tie"] == 0]["gid"]})
    R["ols"][col] = dict(intercept=m.params["Intercept"], slope=m.params["x"], slope_se=m.bse["x"], slope_p=m.pvalues["x"],
                         crossing=t, crossing_se=t_se, logit_slope=lg.params["x"], logit_p=lg.pvalues["x"])
    log("%-10s: slope %.3f (s.e. %.3f, p %.4f); zero crossing %.3f (s.e. %.3f); logit slope %.3f (p %.4f)"
        % (col, m.params["x"], m.bse["x"], m.pvalues["x"], t, t_se, lg.params["x"], lg.pvalues["x"]))

# --- ORIV: Control-based and Cycle-based measures instrument each other -----------
d = P.dropna(subset=["d_lo_control", "d_lo_cycle"]).copy()
stacked = pd.concat([d.assign(x=d["d_lo_control"], z=d["d_lo_cycle"]), d.assign(x=d["d_lo_cycle"], z=d["d_lo_control"])])
fs = smf.ols("x ~ z", stacked).fit(cov_type="cluster", cov_kwds={"groups": stacked["gid"]})
iv = IV2SLS(stacked["diff"], sm.add_constant(stacked[["x"]]), sm.add_constant(stacked[["z"]])).fit()
rng = np.random.default_rng(3)
gids = d["gid"].unique()
boot = []
for _ in range(999):                                    # group bootstrap for the ORIV uncertainty
    sample = pd.concat([stacked[stacked["gid"] == g] for g in rng.choice(gids, len(gids))])
    r = IV2SLS(sample["diff"], sm.add_constant(sample[["x"]]), sm.add_constant(sample[["z"]])).fit()
    boot.append((r.params["const"], r.params["x"], -r.params["const"] / r.params["x"]))
boot = np.array(boot)
R["oriv"] = dict(intercept=float(iv.params["const"]), slope=float(iv.params["x"]), crossing=float(-iv.params["const"] / iv.params["x"]),
                 slope_ci=[float(np.percentile(boot[:, 1], 2.5)), float(np.percentile(boot[:, 1], 97.5))],
                 crossing_ci=[float(np.percentile(boot[:, 2], 2.5)), float(np.percentile(boot[:, 2], 97.5))],
                 first_stage=float(fs.params["z"]), first_stage_F=float((fs.params["z"] / fs.bse["z"]) ** 2))
log("ORIV: slope %.3f (95%% CI [%.2f, %.2f]); zero crossing %.3f (95%% CI [%.2f, %.2f]); first stage %.3f (F %.0f)"
    % (R["oriv"]["slope"], *R["oriv"]["slope_ci"], R["oriv"]["crossing"], *R["oriv"]["crossing_ci"], R["oriv"]["first_stage"], R["oriv"]["first_stage_F"]))
log("Model thresholds: log T = 0 at the Leontief end (lambda = 0); log T = log 2 = 0.693 at Cobb-Douglas")

# --- Exploratory: centre's surplus by the centre's own intensity ------------------
d = P.dropna(subset=["C_comp3"]).copy()
d["tercile"] = pd.qcut(d["C_comp3"], 3, labels=["low", "middle", "high"])
R["surplus_by_centre_composite"] = {str(k): float(v) for k, v in d.groupby("tercile", observed=True)["diff"].mean().items()}
log("Centre - leaf by tercile of the centre's composite:", R["surplus_by_centre_composite"])
save_json(R, "08_h5.json")
log.save()
