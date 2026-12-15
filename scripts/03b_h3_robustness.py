"""
03b_h3_robustness.py -- STEP 3b: is the rejection of H3 robust?

WHY: step 3 rejected H3 at the 5 percent level, but only just (p = 0.03). Before
building on that result we check whether it depends on one session, on the
estimator, or on the treatment of contributions at 0 and 15 tokens.

  (a) leave one session out at a time and redo the test
  (b) wild cluster bootstrap in the Star block
  (c) two-limit Tobit: treats 0 and 15 as censored ("the person might have wanted
      to give less than 0 / more than 15 but could not")
  (d) sign test: count the groups where the leaf gave more vs less
  (e) only interior decisions
  (f) first three vs last three rounds of the Star block
  (g) the same comparison inside each person (her leaf rounds vs her centre rounds)

OUTPUT  outputs/logs/03b_h3_robustness.txt, outputs/results/03b_h3_robustness.json
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats, optimize
from scipy.special import log_ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json, group_table, signflip, wild_boot_p

warnings.filterwarnings("ignore")
D, Q = load()
D = D[D["adv_dec"] == 0].copy()   # analysis rule: only decisions entered by participants are analysed (69 recorded defaults are not choices)
log = Log("03b_h3_robustness.txt")
R = {}
S = D[D["treatment"] == "star"].copy()
GC = group_table(D, "contribution")
v = GC["periphery"] - GC["center"]                         # leaf minus centre, per group
session_of = D.groupby("gid")["session_code"].first()

# (a) leave one session out
jk = {s: signflip(v[session_of[v.index] != s].values, "less") for s in session_of.unique()}
R["leave_one_session_out"] = {k: dict(diff=a, p=b) for k, (a, b) in jk.items()}
diffs = np.array([a for a, b in jk.values()]); ps = np.array([b for a, b in jk.values()])
log("(a) Leave one session out: difference from %.3f to %.3f; one-sided p from %.3f to %.3f; p < 0.05 in %d of %d samples"
    % (diffs.min(), diffs.max(), ps.min(), ps.max(), (ps < .05).sum(), len(ps)))

# (b) wild cluster bootstrap (Star block; the coefficient on 'leaf' compares leaf with centre)
p_wild, t0 = wild_boot_p("contribution ~ leaf + C(block_index) + block_round + partner_adv + C(session_code)", S, "leaf", B=1999)
R["wild_bootstrap_star"] = dict(t=t0, p_two_sided=p_wild)
log("(b) Wild cluster bootstrap: t = %.2f, two-sided p = %.3f" % (t0, p_wild))

# (c) Two-limit Tobit, written out by hand
d = S[S["adv_dec"] == 0].copy()
Xdf = pd.DataFrame({"const": 1.0, "leaf": d["leaf"].astype(float), "block_round": d["block_round"].astype(float),
                    "b2": (d["block_index"] == 2) * 1.0, "b3": (d["block_index"] == 3) * 1.0}, index=d.index)
Xdf = pd.concat([Xdf, pd.get_dummies(d["session_code"], drop_first=True).astype(float)], axis=1)
y, X = d["contribution"].values.astype(float), Xdf.values

def loglik_each(par):
    """Log likelihood of each decision: a density for interior choices, a probability for 0 and 15."""
    b, s = par[:-1], np.exp(par[-1])
    mu = X @ b
    return np.where(y <= 0, log_ndtr((0 - mu) / s),
                    np.where(y >= 15, log_ndtr((mu - 15) / s), stats.norm.logpdf(y, mu, s)))

res = optimize.minimize(lambda p: -loglik_each(p).sum(), np.r_[np.linalg.lstsq(X, y, rcond=None)[0], np.log(4)],
                        method="BFGS", options=dict(maxiter=5000))
# Cluster-robust (sandwich) standard error from each decision's score
h = 1e-5
scores = np.column_stack([(loglik_each(res.x + h * np.eye(len(res.x))[k]) - loglik_each(res.x - h * np.eye(len(res.x))[k])) / (2 * h)
                          for k in range(len(res.x))])
U = pd.DataFrame(scores).groupby(d["gid"].values).sum().values
# Numerical Hessian (second derivatives of the total log likelihood), computed from
# the scores; more accurate than the optimizer's internal approximation.
def total_score(par):
    return np.array([(loglik_each(par + h * np.eye(len(par))[k]) - loglik_each(par - h * np.eye(len(par))[k])).sum() / (2 * h)
                     for k in range(len(par))])
H = np.column_stack([(total_score(res.x + 1e-4 * np.eye(len(res.x))[k]) - total_score(res.x - 1e-4 * np.eye(len(res.x))[k])) / 2e-4
                     for k in range(len(res.x))])
Hinv = np.linalg.inv(-(H + H.T) / 2)
V = Hinv @ (U.T @ U) @ Hinv
j = list(Xdf.columns).index("leaf")
R["tobit"] = dict(leaf_minus_centre=float(res.x[j]), se=float(np.sqrt(V[j, j])), p=float(2 * stats.norm.sf(abs(res.x[j] / np.sqrt(V[j, j])))))
log("(c) Two-limit Tobit: latent leaf - centre %+.3f (s.e. %.3f, p %.3f)" % (R["tobit"]["leaf_minus_centre"], R["tobit"]["se"], R["tobit"]["p"]))

# (d) sign test
n_pos, n_neg = int((v > 0).sum()), int((v < 0).sum())
R["sign_test"] = dict(leaf_higher=n_pos, leaf_lower=n_neg, p_one_sided=float(stats.binomtest(n_pos, n_pos + n_neg, .5, alternative="less").pvalue))
log("(d) Sign test:", R["sign_test"])

# (e) interior decisions only
Si = S[(S["contribution"] > 0) & (S["contribution"] < 15)].groupby(["gid", "pos"])["contribution"].mean().unstack()
R["interior_only"] = dict(zip(["diff", "p"], signflip((Si["periphery"] - Si["center"]).dropna().values, "less")))
log("(e) Interior decisions only:", R["interior_only"])

# (f) early vs late rounds of the Star block
for name, cond in [("rounds_1_3", S["block_round"] <= 3), ("rounds_4_6", S["block_round"] >= 4)]:
    Gx = S[cond].groupby(["gid", "pos"])["contribution"].mean().unstack()
    R[name] = dict(zip(["diff", "p"], signflip((Gx["periphery"] - Gx["center"]).dropna().values, "less")))
    log("(f)", name, R[name])

# (g) within each participant
pc = Q[["c_periphery", "c_center"]].dropna()
dp = pc["c_periphery"] - pc["c_center"]
R["within_person"] = dict(mean=float(dp.mean()), median=float(dp.median()), share_negative=float((dp < 0).mean()), share_positive=float((dp > 0).mean()))
log("(g) Within person:", R["within_person"])
save_json(R, "03b_h3_robustness.json")
log.save()
