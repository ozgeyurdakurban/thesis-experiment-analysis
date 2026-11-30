"""
22_random_effects_tobit.py -- STEP 22 (new): positional effects in a random-effects two-limit Tobit.

WHY: contributions are bounded: nobody can give less than 0 or more than 15
tokens, and about one decision in five is at a bound. Ordinary regressions treat
"0" as if the person wanted exactly zero, although she might have wanted less
(and "15" as exactly fifteen, although she might have wanted more). A Tobit model
treats the bounds as CENSORING of an unobserved ("latent") desired contribution:

    c*_it = x_it' b + u_i + e_it,   e_it ~ Normal(0, s^2),   u_i ~ Normal(0, tau^2)
    observed c_it = 0 if c* <= 0;  15 if c* >= 15;  c* otherwise
    (with whole-number tokens, an interior c means c* lies within [c - 0.5, c + 0.5]).

u_i is a person-specific "random effect" (some people are more generous), and
it is integrated out with Gauss-Hermite quadrature. x_it contains the position
(leaf, centre, Cycle), block and round effects and a dummy for a partner's timed-out decision.
Standard errors are cluster-robust at the group level (sandwich formula).

The positional contrasts are the latent counterparts of H3 and H4:
    leaf - centre,  leaf - regular,  centre - regular
(regular = average of Control and Cycle). Step 3b estimated a pooled Tobit; this
version adds the person effect, which is the right comparison for a within-
subject design.

OUTPUT  outputs/logs/22_random_effects_tobit.txt, outputs/results/22_re_tobit.json
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import log_ndtr, logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json
from src.structural import cluster_sandwich

warnings.filterwarnings("ignore")
D, Q = load()
log = Log("22_random_effects_tobit.txt")
R = {}
GHX, GHW = np.polynomial.hermite.hermgauss(30)

# Decisions that were advanced automatically (timeout) are always recorded as zero; they say nothing about
# preferences and would make the Tobit coefficient on a timeout dummy run off to minus infinity, so they are left out.
d = D[D["adv_dec"] == 0].copy()
d["sid"] = pd.factorize(d["pid"])[0]
cols = ["leaf", "centre", "cyc", "b2", "b3", "round_c", "partner_adv"]
d["b2"], d["b3"] = (d["block_index"] == 2) * 1.0, (d["block_index"] == 3) * 1.0
d["round_c"] = d["block_round"] - 3.5
X = np.column_stack([np.ones(len(d))] + [d[c].values.astype(float) for c in cols])
names = ["const"] + cols
c = d["contribution"].values.astype(float)
lo = np.where(c <= 0, -np.inf, c - 0.5)          # interval for the latent contribution
hi = np.where(c >= 15, np.inf, c + 0.5)
sid = d["sid"].values
n_people = sid.max() + 1
gid_person = d.groupby("sid")["gid"].first().values

def log_interval(lo_, hi_, mean, s):
    """log P(lo < mean + e < hi) for e ~ Normal(0, s^2), computed in a numerically safe way."""
    zl, zh = (lo_ - mean) / s, (hi_ - mean) / s
    upper = zl > 0
    a, b = np.where(upper, -zh, zl), np.where(upper, -zl, zh)
    la, lb = log_ndtr(a), log_ndtr(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = lb + np.log1p(-np.exp(np.minimum(la - lb, -1e-300)))
    return np.where(np.isfinite(out), out, -700.0)

def ll_by_person(par):
    beta, log_tau, log_s = par[:len(names)], par[-2], par[-1]
    mean = X @ beta
    lp = log_interval(lo[:, None], hi[:, None], mean[:, None] + np.sqrt(2) * np.exp(log_tau) * GHX[None, :], np.exp(log_s))
    per = np.zeros((n_people, len(GHX)))
    np.add.at(per, sid, lp)
    return logsumexp(per + np.log(GHW / np.sqrt(np.pi))[None, :], axis=1)

x0 = np.concatenate([[6.0], np.zeros(len(cols)), [np.log(3.0), np.log(3.0)]])
res = minimize(lambda p: -ll_by_person(p).sum(), x0, method="BFGS", options=dict(maxiter=3000, gtol=1e-6))
V = cluster_sandwich(ll_by_person, res.x, gid_person)
b, se = res.x, np.sqrt(np.diag(V))
R["coef"] = {n: dict(value=float(b[i]), se=float(se[i])) for i, n in enumerate(names)}
R["tau"], R["s"], R["loglik"] = float(np.exp(b[-2])), float(np.exp(b[-1])), float(-res.fun)
log("Random-effects two-limit Tobit (%d decisions, %d people): logL %.2f; person s.d. tau = %.2f, noise s = %.2f"
    % (len(d), n_people, -res.fun, R["tau"], R["s"]))
log("Coefficients (cluster-robust s.e.):", {n: "%.3f (%.3f)" % (b[i], se[i]) for i, n in enumerate(names)})

# Positional contrasts (latent tokens)
ix = {n: i for i, n in enumerate(names)}
contrasts = {"leaf_minus_centre": {"leaf": 1, "centre": -1},
             "leaf_minus_regular": {"leaf": 1, "cyc": -0.5},
             "centre_minus_regular": {"centre": 1, "cyc": -0.5}}
R["contrasts"] = {}
for k, w in contrasts.items():
    L = np.zeros(len(b))
    for n, v in w.items():
        L[ix[n]] = v
    est, s_ = float(L @ b), float(np.sqrt(L @ V @ L))
    z = est / s_
    R["contrasts"][k] = dict(value=est, se=s_, p_two=float(2 * stats.norm.sf(abs(z))), p_one_less=float(stats.norm.cdf(z)))
    log("%-22s %+.3f latent tokens (s.e. %.3f); two-sided p %.3f; one-sided (H1: < 0) p %.3f"
        % (k, est, s_, R["contrasts"][k]["p_two"], R["contrasts"][k]["p_one_less"]))
save_json(R, "22_re_tobit.json")
log.save()
