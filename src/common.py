"""
src/common.py -- small tools that many scripts share.

Reading guide for non-programmers
---------------------------------
A "function" (the blocks that start with `def`) is a reusable recipe: it takes
some inputs, does a calculation, and returns a result. The scripts in the
`scripts/` folder call these recipes by name, so each statistical procedure is
written (and checked) only once.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

# Make the top-level folder importable, so `import config` works from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

LOG2 = np.log(2.0)   # log(2) appears often: the Leontief prediction for the leaf


# ---------------------------------------------------------------------------
# Loading the prepared data
# ---------------------------------------------------------------------------
def load():
    """Return the two tables built by script 00.

    D : one row per participant and round (3,996 rows = 222 people x 18 rounds)
    Q : one row per participant (222 rows) with questionnaire answers and
        summaries of each person's behaviour.
    """
    D = pd.read_pickle(config.DERIVED / "decisions.pkl")
    Q = pd.read_pickle(config.DERIVED / "participants.pkl")
    return D, Q


# ---------------------------------------------------------------------------
# Group-level randomization ("sign-flip") test
# ---------------------------------------------------------------------------
# Groups of three are the independent units of the experiment: members of one
# group influence each other, members of different groups never meet. For a
# comparison between two positions we therefore compute ONE number per group
# (for example "leaf contribution minus centre contribution", averaged over the
# rounds) and test whether the average of these 74 numbers differs from zero.
#
# The sign-flip test asks: if positions truly made no difference, each group's
# difference would be equally likely to be positive or negative. We randomly
# flip the signs many times and see how often the flipped average is as extreme
# as the real one. That share is the p-value. No normality assumption is needed.
_RNG = np.random.default_rng(config.SEED)
_SIGNS = _RNG.choice([1.0, -1.0], size=(config.N_SIGNFLIP, 200))


def signflip(values, side="two"):
    """Randomization test of 'mean = 0' for one value per group.

    side = "two"     : is the mean different from zero?
    side = "less"    : is the mean significantly NEGATIVE?
    side = "greater" : is the mean significantly POSITIVE?
    Returns (observed mean, p-value).
    """
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]                          # drop missing values
    m = v.mean()                                 # the observed average difference
    flipped = (_SIGNS[:, :len(v)] * v).mean(1)   # 100,000 averages with random signs
    if side == "two":
        p = (np.abs(flipped) >= abs(m) - 1e-12).mean()
    elif side == "less":
        p = (flipped <= m + 1e-12).mean()
    else:
        p = (flipped >= m - 1e-12).mean()
    return float(m), float(p)


def tost(values, delta, alpha=0.05):
    """Equivalence test (two one-sided t-tests, Schuirmann 1987).

    A small p-value means: the true mean lies inside (-delta, +delta), i.e. the
    two positions are 'practically the same' within delta tokens.
    Returns (p-value, lower and upper bound of the 90% confidence interval).
    """
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    n = len(v)
    se = v.std(ddof=1) / np.sqrt(n)
    m = v.mean()
    t_crit = stats.t.ppf(1 - alpha, n - 1)
    p = max(stats.t.sf((m + delta) / se, n - 1),     # test 1: mean > -delta ?
            stats.t.cdf((m - delta) / se, n - 1))    # test 2: mean < +delta ?
    return float(p), float(m - t_crit * se), float(m + t_crit * se)


def ttest1(values):
    """Ordinary one-sample t-test of mean = 0. Returns (t, p)."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    r = stats.ttest_1samp(v, 0)
    return float(r.statistic), float(r.pvalue)


def wilcox(values):
    """Wilcoxon signed-rank test (a rank-based alternative to the t-test)."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    v = v[v != 0]
    return float(stats.wilcoxon(v).pvalue) if len(v) > 5 else np.nan


# ---------------------------------------------------------------------------
# Wild cluster bootstrap (Cameron, Gelbach and Miller 2008)
# ---------------------------------------------------------------------------
# Regression standard errors that "cluster" by group allow observations within
# a group to be correlated. With only a few dozen clusters these standard errors
# can be too small. The wild cluster bootstrap re-creates the data many times by
# randomly flipping the sign of each cluster's residuals (keeping the null
# hypothesis imposed) and checks how unusual the real t-statistic is.
def wild_boot_p(formula, data, coef, group="gid", B=config.N_WILD, seed=1, weights="rademacher"):
    """Two-sided wild-cluster-bootstrap p-value for one regression coefficient.

    formula : regression written in R/patsy style, e.g. "contribution ~ leaf + C(session_code)"
    coef    : name of the coefficient to test (null hypothesis: it equals zero)
    group   : column that defines the clusters (groups by default; sessions also possible)
    weights : "rademacher" (+1/-1) or "webb" (six-point weights, better with very few clusters)
    """
    rng = np.random.default_rng(seed)
    full = smf.ols(formula, data).fit()
    rows = full.model.data.row_labels
    d = data.loc[rows].copy()
    g = d[group].values
    fit = smf.ols(formula, d).fit(cov_type="cluster", cov_kwds={"groups": g})
    t0 = fit.params[coef] / fit.bse[coef]                     # the real t-statistic
    y, X = full.model.endog, full.model.exog
    j = full.model.exog_names.index(coef)
    Xr = np.delete(X, j, axis=1)                               # restricted model: coef = 0
    yhat = Xr @ np.linalg.lstsq(Xr, y, rcond=None)[0]
    u = y - yhat                                               # restricted residuals
    clusters, inv = np.unique(g, return_inverse=True)
    G, (N, K) = len(clusters), X.shape
    XtXi = np.linalg.pinv(X.T @ X)
    if weights == "webb":
        pts = np.array([-np.sqrt(1.5), -1, -np.sqrt(.5), np.sqrt(.5), 1, np.sqrt(1.5)])
    ts = np.empty(B)
    for b in range(B):
        w = (rng.choice([-1.0, 1.0], size=G) if weights == "rademacher" else rng.choice(pts, size=G))[inv]
        ys = yhat + u * w                                       # a re-created data set
        bb = XtXi @ X.T @ ys
        e_ = ys - X @ bb
        S = np.zeros((K, K))
        for k in range(G):                                      # cluster-robust variance
            sc = X[inv == k].T @ e_[inv == k]
            S += np.outer(sc, sc)
        V = G / (G - 1) * (N - 1) / (N - K) * XtXi @ S @ XtXi
        ts[b] = bb[j] / np.sqrt(V[j, j])
    return float((np.abs(ts) >= abs(t0)).mean()), float(t0)


# ---------------------------------------------------------------------------
# Correction for testing many hypotheses at once
# ---------------------------------------------------------------------------
def holm(pvalues):
    """Holm (1979) adjusted p-values: controls the chance of ANY false rejection."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for k, i in enumerate(order):
        running_max = max(running_max, (m - k) * p[i])
        adjusted[i] = min(1.0, running_max)
    return adjusted


# ---------------------------------------------------------------------------
# Group-by-position table
# ---------------------------------------------------------------------------
def group_table(D, value):
    """Average of `value` for each group (rows) and each position (columns).

    The column 'regular' is the average of Control and Cycle, the two blocks
    in which every player is a member of the same three-player complete network.
    """
    G = D.pivot_table(index="gid", columns="pos", values=value, aggfunc="mean")
    G["regular"] = (G["control"] + G["cycle"]) / 2
    return G


# ---------------------------------------------------------------------------
# Writing results
# ---------------------------------------------------------------------------
class Log:
    """Prints lines to the screen AND keeps them, to save as a text file at the end."""

    def __init__(self, name):
        self.path = config.LOGS / name
        self.lines = []

    def __call__(self, *parts):
        line = " ".join(str(p) for p in parts)
        print(line)
        self.lines.append(line)

    def save(self):
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def save_json(results, name):
    """Save a dictionary of numbers as a JSON file in outputs/results/."""
    def convert(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    with open(config.RESULTS / name, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, default=convert, ensure_ascii=False)


def read_json(name):
    """Read a JSON results file written by an earlier script."""
    with open(config.RESULTS / name, encoding="utf-8") as f:
        return json.load(f)


def logit(p):
    """Log odds: log(p / (1 - p)). Turns a share between 0 and 1 into any real number."""
    return np.log(p) - np.log1p(-p)


# ---------------------------------------------------------------------------
# Two-stage least squares with cluster-robust standard errors
# ---------------------------------------------------------------------------
# Instrumental variables (IV) are used when a regressor is correlated with the
# error term (for example, a lagged dependent variable in a model with person
# fixed effects). An instrument must move the problematic regressor but have no
# direct effect on the outcome. 2SLS first predicts the regressor from the
# instruments, then uses the prediction in place of the regressor.
def iv2sls_cluster(y, X_exog, X_endog, Z, groups):
    """2SLS estimates with cluster-robust standard errors.

    y        : outcome (1-D array)
    X_exog   : exogenous regressors INCLUDING a constant column (2-D array, or DataFrame)
    X_endog  : endogenous regressors (2-D array or DataFrame)
    Z        : excluded instruments (at least as many columns as X_endog)
    groups   : cluster labels (one per row)
    Returns a dictionary with coefficients, standard errors, the first-stage
    F statistics (Sanderson-Windmeijer style is not computed; a simple
    cluster-robust Wald F of the excluded instruments for each endogenous
    regressor is reported) and Hansen's J test of over-identification.
    """
    names = list(getattr(X_endog, "columns", [f"endog{j}" for j in range(np.asarray(X_endog).shape[1])])) + \
        list(getattr(X_exog, "columns", [f"exog{j}" for j in range(np.asarray(X_exog).shape[1])]))
    y = np.asarray(y, float)
    Xx, Xn, Zx = np.asarray(X_exog, float), np.asarray(X_endog, float), np.asarray(Z, float)
    X = np.column_stack([Xn, Xx])                       # all regressors
    Zall = np.column_stack([Zx, Xx])                    # all instruments (excluded + exogenous)
    g = pd.factorize(np.asarray(groups))[0]
    G = g.max() + 1
    N, K = X.shape
    # 2SLS = GMM with weight (Z'Z)^-1
    ZZi = np.linalg.pinv(Zall.T @ Zall)
    A = X.T @ Zall @ ZZi
    b = np.linalg.solve(A @ Zall.T @ X, A @ Zall.T @ y)
    u = y - X @ b
    # cluster-robust variance
    S = np.zeros((Zall.shape[1], Zall.shape[1]))
    for k in range(G):
        idx = g == k
        s = Zall[idx].T @ u[idx]
        S += np.outer(s, s)
    Binv = np.linalg.inv(A @ Zall.T @ X)
    V = Binv @ (A @ S @ A.T) @ Binv.T * G / (G - 1) * (N - 1) / (N - K)
    se = np.sqrt(np.diag(V))
    # Hansen J statistic (robust over-identification test), using the efficient weight S^-1
    L = Zall.shape[1] - K
    J, pJ = np.nan, np.nan
    if L > 0:
        gbar = Zall.T @ u
        J = float(gbar @ np.linalg.pinv(S) @ gbar)
        pJ = float(stats.chi2.sf(J, L))
    # first-stage F for each endogenous regressor (cluster-robust Wald test of the excluded instruments)
    F = []
    for j in range(Xn.shape[1]):
        fs = sm.OLS(Xn[:, j], Zall).fit(cov_type="cluster", cov_kwds={"groups": g})
        R_ = np.zeros((Zx.shape[1], Zall.shape[1]))
        R_[:, :Zx.shape[1]] = np.eye(Zx.shape[1])
        F.append(float(fs.wald_test(R_, scalar=True).statistic) / Zx.shape[1])
    return dict(coef=dict(zip(names, b)), se=dict(zip(names, se)), first_stage_F=F, hansen_J=J, hansen_p=pJ, n=N, clusters=G)


# ---------------------------------------------------------------------------
# Fast fractional logit with participant fixed effects
# ---------------------------------------------------------------------------
def fractional_logit_fe(y, X, person, iters=50):
    """Coefficients of a fractional logit of a share y on regressors X with one
    intercept per person (Papke and Wooldridge 1996), by Newton's method.

    The person intercepts are "concentrated out" at every step (their Newton
    updates are solved in closed form), so the estimator is very fast and can be
    used inside simulations. It gives the same coefficients as statsmodels' GLM
    with person dummies (checked in scripts/25).
    """
    sid = pd.factorize(np.asarray(person))[0]
    n, K = sid.max() + 1, X.shape[1]
    a, b = np.zeros(n), np.zeros(K)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a[sid] + X @ b)))
        w, r = p * (1 - p), y - p
        h, ra = np.bincount(sid, w, n), np.bincount(sid, r, n)
        v = np.zeros((n, K))
        np.add.at(v, sid, w[:, None] * X)
        H = (X * w[:, None]).T @ X - (v / h[:, None]).T @ v        # Hessian for b with the intercepts profiled out
        g = X.T @ r - (v * (ra / h)[:, None]).sum(0)
        db = np.linalg.lstsq(H, g, rcond=None)[0]
        a += (ra - v @ db) / h
        b += db
        if np.abs(db).max() < 1e-10:
            break
    return b
