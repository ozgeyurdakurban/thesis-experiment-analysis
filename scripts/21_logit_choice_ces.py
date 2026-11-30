"""
21_logit_choice_ces.py -- STEP 21 (new): a logit (quantal) choice model with CES utility.

WHY: the structural model of step 5 puts the decision noise on the log odds of
the giving share. That is convenient, but it is an assumption. A different and
popular way to model noisy choice is the LOGIT (quantal response) model
(McFadden 1974; McKelvey and Palfrey 1995): a participant chooses among the
possible contributions, and better options are chosen more often:

    P(choose a) = exp(kappa * v(a)) / sum over b of exp(kappa * v(b))

  v(a)  = log of her CES utility if she contributes a tokens, given what her
          neighbours contribute in the same round:
            private consumption X(a) = W - theta * a,  moral good Y(a) = a  (lambda = 0)
            U = [X^rho + eta^(1-rho) * Y^rho]^(1/rho),  rho = (sigma - 1) / sigma
  kappa = precision (kappa = 0: random choice; large kappa: always the best option)

Intensity eta varies across people (log-normal, integrated out) and drifts with
block and round, as in step 5. A small "tremble" probability epsilon of choosing
at random is added (Harless and Camerer 1994).

ZEROS. With sigma <= 1 the CES utility of giving nothing is zero (a zero would be
impossible), while with sigma > 1 it is positive. Letting zeros enter would
therefore favour sigma > 1 for a reason unrelated to price responses. We avoid
this by modelling the AMOUNT GIVEN, CONDITIONAL ON GIVING (a hurdle structure):
the choice set is {1, ..., 15} and decisions with a zero contribution are left
out (their frequency by position is reported separately). sigma is then
identified only by how positive contributions respond to the price of giving.

We trace the likelihood over a grid of sigma values (a "profile"), including the
exact Leontief (sigma = 0) and Cobb-Douglas (sigma = 1) cases. If the best fit is
again at or near sigma = 0, the location of participants in the CES family does
not depend on how the noise is modelled.

Runtime: about 10-20 minutes.
OUTPUT  outputs/logs/21_logit_choice_ces.txt, outputs/results/21_logit_choice.json
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json

warnings.filterwarnings("ignore")
D, Q = load()
log = Log("21_logit_choice_ces.txt")
R = {}
GHX, GHW = np.polynomial.hermite.hermgauss(16)
LOGW = np.log(GHW / np.sqrt(np.pi))

ALL = D[D["adv_dec"] == 0]
S = ALL[ALL["contribution"] > 0].reset_index(drop=True)          # amount given, conditional on giving
sid = pd.factorize(S["pid"])[0]
n_people = sid.max() + 1
c_obs = S["contribution"].values.astype(int)
acts = np.arange(1.0, 16.0)                                               # possible positive contributions
X = S["W"].values[:, None] - S["theta"].values[:, None] * acts[None, :]   # private consumption for each action
logX = np.log(X)
logY = np.log(acts)
Z = np.column_stack([(S["block_index"] == 2) * 1.0, (S["block_index"] == 3) * 1.0, S["block_round"].values - 3.5])
rows = np.arange(len(S))
col = c_obs - 1                                                             # column of the chosen action

def log_utility(log_eta, sigma):
    """v(a) = log U for every decision (rows) and action (columns), for given log eta (rows)."""
    if sigma == 0.0:                                     # Leontief: U = min(X, Y / eta)
        return np.minimum(logX, logY[None, :] - log_eta[:, None])
    if sigma == 1.0:                                     # Cobb-Douglas limit (up to a constant): (log X + eta log Y) / (1 + eta)
        eta = np.exp(log_eta)[:, None]
        return (logX + eta * logY[None, :]) / (1 + eta)
    rho = (sigma - 1) / sigma
    with np.errstate(invalid="ignore", over="ignore"):
        lse = np.logaddexp(rho * logX, (1 - rho) * log_eta[:, None] + rho * logY[None, :])
        v = lse / rho
    return np.where(np.isnan(v), -np.inf, v)

def ll_by_person(par, sigma):
    mu, log_tau, log_kappa, logit_eps = par[:4]
    g = par[4:7]
    tau, kappa = np.exp(log_tau), np.exp(log_kappa)
    eps = 1 / (1 + np.exp(-logit_eps))
    base = mu + Z @ g
    per = np.zeros((n_people, len(GHX)))
    for k, xk in enumerate(GHX):
        v = log_utility(base + np.sqrt(2) * tau * xk, sigma)
        v = v - np.max(v, axis=1, keepdims=True)                     # stabilize: best action has v = 0
        kv = kappa * v
        lp = kv[rows, col] - logsumexp(kv, axis=1)                    # logit probability of the chosen action
        lp = np.logaddexp(np.log1p(-eps) + lp, np.log(eps / 15))      # mix with the tremble
        np.add.at(per[:, k], sid, lp)
    return logsumexp(per + LOGW[None, :], axis=1)

def fit(sigma, x0):
    f = lambda p: -ll_by_person(p, sigma).sum()
    r = minimize(f, x0, method="L-BFGS-B", options=dict(maxiter=2000))
    return r

def expected_by_position(par, sigma):
    """Model-implied average contribution at each position (averaging over intensity draws)."""
    mu, log_tau, log_kappa, logit_eps = par[:4]
    g = par[4:7]
    tau, kappa, eps = np.exp(log_tau), np.exp(log_kappa), 1 / (1 + np.exp(-logit_eps))
    base = mu + Z @ g
    Ec = np.zeros(len(S))
    for k, xk in enumerate(GHX):
        v = log_utility(base + np.sqrt(2) * tau * xk, sigma)
        v = v - np.max(v, axis=1, keepdims=True)
        p = np.exp(kappa * v - logsumexp(kappa * v, axis=1, keepdims=True))
        p = (1 - eps) * p + eps / 15
        Ec += np.exp(LOGW[k]) * (p @ acts)
    return pd.Series(Ec).groupby(S["pos3"].values).mean().to_dict()

R["zero_share_by_position"] = ALL.groupby("pos3")["zero"].mean().to_dict()
R["n_decisions_positive"], R["n_people"] = len(S), int(n_people)
log("Share of zero contributions by position (modelled separately):", {k: round(v, 3) for k, v in R["zero_share_by_position"].items()},
    "| %d positive decisions of %d people" % (len(S), n_people))
x0 = np.array([np.log(0.33), np.log(0.8), np.log(10.0), -3.0, -0.2, -0.3, -0.08])
grid = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.75, 1.0, 1.5]
profile = []
best = None
for sg in grid:
    r = fit(sg, x0)
    profile.append(dict(sigma=sg, loglik=-r.fun, kappa=float(np.exp(r.x[2])), tremble=float(1 / (1 + np.exp(-r.x[3]))),
                        median_eta=float(np.exp(r.x[0])), tau=float(np.exp(r.x[1]))))
    log("sigma %.2f: logL %.2f | precision kappa %.1f, tremble %.3f, median eta %.3f, tau %.2f"
        % (sg, -r.fun, profile[-1]["kappa"], profile[-1]["tremble"], profile[-1]["median_eta"], profile[-1]["tau"]))
    if best is None or -r.fun > best[1]:
        best = (sg, -r.fun, r.x)
    x0 = r.x                                              # warm start for the next grid point
R["profile"] = profile
P = pd.DataFrame(profile)
ll_le, ll_cd = P.loc[P["sigma"] == 0.0, "loglik"].item(), P.loc[P["sigma"] == 1.0, "loglik"].item()
R["best_sigma_on_grid"], R["LR_cd_vs_best"], R["LR_leontief_vs_best"] = best[0], 2 * (best[1] - ll_cd), 2 * (best[1] - ll_le)
R["LR_leontief_vs_cd"] = 2 * (ll_le - ll_cd)
# 95% profile interval for sigma: grid points whose deviance is below the chi-square(1) critical value,
# with linear interpolation between grid points
P["dev"] = 2 * (P["loglik"].max() - P["loglik"])
crit = stats.chi2.ppf(0.95, 1)
inside = P[P["dev"] <= crit]["sigma"]
def cross(i_out, i_in):
    a, b_ = P.iloc[i_out], P.iloc[i_in]
    return float(a["sigma"] + (crit - a["dev"]) * (b_["sigma"] - a["sigma"]) / (b_["dev"] - a["dev"]))
i_lo, i_hi = P.index[P["sigma"] == inside.min()][0], P.index[P["sigma"] == inside.max()][0]
R["profile_ci95"] = [cross(i_lo - 1, i_lo) if i_lo > 0 else 0.0, cross(i_hi + 1, i_hi) if i_hi < len(P) - 1 else float("nan")]
log("95%% profile interval for sigma (interpolated): [%.3f, %.3f]" % tuple(R["profile_ci95"]))
log("Best sigma on the grid: %.2f | 2 x (logL best - logL Cobb-Douglas) = %.1f | 2 x (logL best - logL Leontief) = %.2f"
    % (best[0], R["LR_cd_vs_best"], R["LR_leontief_vs_best"]))
# Fit check: average contribution by position implied by the best model and by Cobb-Douglas
r_cd = fit(1.0, best[2])
R["fit_by_position"] = dict(observed=S.groupby("pos3")["contribution"].mean().to_dict(),
                            best=expected_by_position(best[2], best[0]), cobb_douglas=expected_by_position(r_cd.x, 1.0))
log("Average POSITIVE contribution by position: observed", {k: round(v, 2) for k, v in R["fit_by_position"]["observed"].items()},
    "| best model", {k: round(v, 2) for k, v in R["fit_by_position"]["best"].items()},
    "| Cobb-Douglas", {k: round(v, 2) for k, v in R["fit_by_position"]["cobb_douglas"].items()})
save_json(R, "21_logit_choice.json")
log.save()
