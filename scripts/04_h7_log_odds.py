"""
04_h7_log_odds.py -- STEP 4: hypothesis H7 (positional differences in the log odds of the giving share).

THE IDEA. Tokens alone hide the prices. The model says an interior agent gives
a SHARE pi of her full income, and the log odds of that share change across
positions by amounts that do not depend on how generous she is:

    D1 = (log odds at the centre) - (log odds as a regular member) = (sigma - 1) * g1(lambda)
    D2 = (log odds at the leaf)   - (log odds as a regular member) = (sigma - 1) * g2(lambda)
    g1(lambda) = log((1 + 1.5*lambda) / (1 + lambda))  >= 0
    g2(lambda) = log((2 + lambda) / (1 + lambda))       >  0

Two restrictions follow (hypothesis H7):
  (i)  D1 and D2 do not depend on the person's intensity;
  (ii) (D1, D2) must lie in the set the model can generate; in particular D1*D2 >= 0.

Benchmarks (results, not hypotheses):
  Cobb-Douglas (sigma = 1): D1 = D2 = 0, the leaf gives the SAME share.
  Leontief, no impact weight (sigma = 0, lambda = 0): D1 = 0, D2 = -log 2,
  i.e. the odds of the leaf's share are exactly HALF of the regular member's.

OUTPUT  outputs/logs/04_h7_log_odds.txt, outputs/results/04_h7.json,
        data/derived/participant_log_odds.pkl (private)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats, optimize
import statsmodels.api as sm
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.common import load, Log, save_json, group_table, signflip, LOG2

warnings.filterwarnings("ignore")
D, Q = load()
log = Log("04_h7_log_odds.txt")
R = {}
g1 = lambda l: np.log((1 + 1.5 * l) / (1 + l))
g2 = lambda l: np.log((2 + l) / (1 + l))

# Entered decisions of participants who contribute at least once (a person who
# never gives has no defined log odds).
R0 = D[D["adv_dec"] == 0]
never = R0.groupby("pid")["contribution"].max().loc[lambda s: s == 0].index
x = R0[~R0["pid"].isin(never)].copy()

# --- (a) Fractional logit with participant fixed effects --------------------------
# A "fractional logit" models a share between 0 and 1 directly, so its coefficients
# are differences in log odds -- exactly D1 and D2 (Papke and Wooldridge 1996).
fl = smf.glm("share ~ leaf + centre + cyc + partner_adv + C(block_index) + block_round + C(pid)", x,
             family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": x["gid"]})
names = list(fl.params.index)
# The regular member is the average of Control (baseline) and Cycle, so subtract half the Cycle coefficient.
L = np.zeros((2, len(names)))
L[0, names.index("centre")], L[0, names.index("cyc")] = 1, -0.5
L[1, names.index("leaf")], L[1, names.index("cyc")] = 1, -0.5
Dhat = L @ fl.params.values
V = L @ fl.cov_params().values @ L.T
se = np.sqrt(np.diag(V))
D1, D2 = Dhat
R["fractional_logit"] = dict(D1=D1, se_D1=se[0], D2=D2, se_D2=se[1], corr=float(V[0, 1] / se[0] / se[1]),
                             n_participants=int(x["pid"].nunique()), n_decisions=int(len(x)))
log("(a) Fractional logit (%d participants, %d decisions): D1 = %.3f (s.e. %.3f), D2 = %.3f (s.e. %.3f)"
    % (x["pid"].nunique(), len(x), D1, se[0], D2, se[1]))

# --- (b) The same moments participant by participant ------------------------------
A = Q[["pid", "gid", "lo_regular", "lo_center", "lo_periphery"]].dropna().copy()
A["d1"], A["d2"] = A["lo_center"] - A["lo_regular"], A["lo_periphery"] - A["lo_regular"]
G = A.groupby("gid")[["d1", "d2"]].mean()
R["participant_level"] = dict(D1=float(G["d1"].mean()), D2=float(G["d2"].mean()), n_participants=len(A), n_groups=len(G),
                              share_leaf_below=float((A["d2"] < 0).mean()))
GS = group_table(R0, "share")
R["groups_leaf_share_below_regular"] = int(((GS["periphery"] - GS["regular"]) < 0).sum())
log("(b) Participant level: D1 = %.3f, D2 = %.3f; leaf below regular for %.1f%% of participants; in %d of %d groups (shares)"
    % (G["d1"].mean(), G["d2"].mean(), 100 * (A["d2"] < 0).mean(), R["groups_leaf_share_below_regular"], len(GS)))

# --- (c) Benchmark points ----------------------------------------------------------
wald = lambda vec: float(vec @ np.linalg.solve(V, vec))
R["benchmarks"] = dict(wald_cobb_douglas=wald(np.array([D1, D2])), p_cobb_douglas=float(stats.chi2.sf(wald(np.array([D1, D2])), 2)),
                       wald_leontief=wald(np.array([D1, D2 + LOG2])), p_leontief=float(stats.chi2.sf(wald(np.array([D1, D2 + LOG2])), 2)),
                       p_D1_zero=float(2 * stats.norm.sf(abs(D1 / se[0]))), p_D2_minus_log2=float(2 * stats.norm.sf(abs((D2 + LOG2) / se[1]))),
                       sigma_if_lambda0=1 + D2 / LOG2, se_sigma_if_lambda0=se[1] / LOG2)
log("(c) Cobb-Douglas Wald %.1f (p %.2g); Leontief Wald %.2f (p %.3f); D1 = 0: p %.4f; D2 = -log2: p %.3f; sigma (lambda = 0) = %.3f (s.e. %.3f)"
    % (R["benchmarks"]["wald_cobb_douglas"], R["benchmarks"]["p_cobb_douglas"], R["benchmarks"]["wald_leontief"], R["benchmarks"]["p_leontief"],
       R["benchmarks"]["p_D1_zero"], R["benchmarks"]["p_D2_minus_log2"], 1 + D2 / LOG2, se[1] / LOG2))

# --- (d) Distance from the set of attainable moments -------------------------------
def distance_to_model(dvec):
    """Smallest weighted distance between dvec and any (sigma - 1) * (g1, g2) with sigma, lambda >= 0."""
    Vi = np.linalg.inv(V)
    best = (np.inf, None)
    for lam0 in [0, .05, .2, .5, 1, 2, 4, 8, 20]:
        for s0 in [0, .3, .7, 1.0, 1.5, 3]:
            f = lambda p: (lambda r: r @ Vi @ r)(dvec - (p[0] - 1) * np.array([g1(p[1]), g2(p[1])]))
            r = optimize.minimize(f, [s0, lam0], method="L-BFGS-B", bounds=[(0, 50), (0, 200)])
            if r.fun < best[0]:
                best = (r.fun, r.x)
    return best

J, (s_hat, l_hat) = distance_to_model(np.array([D1, D2]))
d_star = (s_hat - 1) * np.array([g1(l_hat), g2(l_hat)])         # closest attainable point
# p-value: simulate estimates from the closest attainable point and see how often they lie this far away
sims = np.random.default_rng(1).multivariate_normal(d_star, V, size=1500)
J_sim = np.array([distance_to_model(s)[0] for s in sims])
R["distance_test"] = dict(J=float(J), p=float((J_sim >= J - 1e-9).mean()), sigma_projection=float(s_hat), lambda_projection=float(l_hat))
# Intersection-union test of D1*D2 >= 0 against "D1 > 0 and D2 < 0": reject only if BOTH one-sided tests reject
p1, p2 = stats.norm.sf(D1 / se[0]), stats.norm.cdf(D2 / se[1])
R["intersection_union"] = dict(p_D1_positive=float(p1), p_D2_negative=float(p2), p=float(max(p1, p2)))
log("(d) Distance to the model set J = %.3f (simulated p %.4f), projection (sigma, lambda) = (%.3f, %.3f); intersection-union p = %.4f"
    % (J, R["distance_test"]["p"], s_hat, l_hat, max(p1, p2)))

# --- (e) Independence from intensity -----------------------------------------------
x2 = x.merge(Q[["pid", "z_comp3", "dict_lo", "lo_control"]], on="pid", how="left")
x2["z_dict"] = (x2["dict_lo"] - Q["dict_lo"].mean()) / Q["dict_lo"].std()
x2["z_loc"] = (x2["lo_control"] - Q["lo_control"].mean()) / Q["lo_control"].std()
R["independence"] = {}
for zv, sample in [("z_comp3", x2), ("z_dict", x2), ("z_loc", x2[x2["treatment"] != "control"])]:
    dd = sample.dropna(subset=[zv]).copy()
    dd["lz"], dd["cz"] = dd["leaf"] * dd[zv], dd["centre"] * dd[zv]         # position x intensity interactions
    form = "share ~ leaf + centre + lz + cz + partner_adv + C(block_index) + block_round + C(pid)" + (" + cyc" if zv != "z_loc" else "")
    f = smf.glm(form, dd, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": dd["gid"]})
    R["independence"][zv] = dict(leaf_x=f.params["lz"], p_leaf_x=f.pvalues["lz"], centre_x=f.params["cz"], p_centre_x=f.pvalues["cz"],
                                 p_joint=float(stats.chi2.sf(float(f.params[["lz", "cz"]].values @ np.linalg.inv(f.cov_params().loc[["lz", "cz"], ["lz", "cz"]].values) @ f.params[["lz", "cz"]].values), 2)))   # joint Wald (chi2) on the two interactions
    log("(e) Intensity measure %-8s: leaf x z %+.3f (p %.3f), centre x z %+.3f (p %.3f), joint p %.3f"
        % (zv, f.params["lz"], f.pvalues["lz"], f.params["cz"], f.pvalues["cz"], R["independence"][zv]["p_joint"]))

# --- (f) Individual elasticities (under lambda = 0) ---------------------------------
A["sigma_i"] = 1 + A["d2"] / LOG2
R["individual"] = dict(median=float(A["sigma_i"].median()), q25=float(A["sigma_i"].quantile(.25)), q75=float(A["sigma_i"].quantile(.75)),
                       share_below_1=float((A["sigma_i"] < 1).mean()), share_at_least_05=float((A["sigma_i"] >= .5).mean()),
                       quadrants=dict(I=float(((A["d1"] > 0) & (A["d2"] > 0)).mean()), II=float(((A["d1"] < 0) & (A["d2"] > 0)).mean()),
                                      III=float(((A["d1"] < 0) & (A["d2"] < 0)).mean()), IV=float(((A["d1"] > 0) & (A["d2"] < 0)).mean())))
log("(f) Individual sigma_i:", R["individual"])
A.to_pickle(config.DERIVED / "participant_log_odds.pkl")
save_json(R, "04_h7.json")
log.save()
