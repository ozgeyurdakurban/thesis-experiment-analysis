"""
src/structural.py -- the structural (model-based) likelihood used in Chapter 3.

What "structural" means here
----------------------------
Instead of only comparing averages, we write down the choice rule implied by
the CES model of Chapter 2 and ask which parameter values make the observed
contributions most likely ("maximum likelihood").

The model says that an interior agent gives a share pi of her full income W,
and that the log odds of that share are

    log[pi/(1-pi)] = log(eta_i) + (1 - sigma) * log(p_position(lambda))

  eta_i   = prosocial intensity of participant i (how much she cares about giving)
  sigma   = elasticity of substitution between private money and the moral good
  lambda  = impact weight (does she value the benefit to others, or only the act?)
  p       = price of the moral good at her position = theta / (1 + lambda*(Lambda-1))

We add (i) block and round effects, because contributions decline with
repetition, (ii) a random error, and (iii) person-to-person differences in eta.
Contributions are whole numbers between 0 and 15, so a recorded contribution c
tells us only that the "latent" (unrounded) choice lay between c-0.5 and c+0.5;
choices of 0 or 15 are "censored" (the true wish could be below 0 or above 15).
The likelihood uses exactly this information ("interval-censored likelihood").

Optional extensions used in the robustness and extension scripts:
  psi            a shift for the star centre that the model does NOT contain
                 (used to check whether the centre's extra giving drives sigma)
  psi_by_order   three centre shifts, one for each position of the Star block
                 in the sequence (does the centre's surplus grow with experience?)
  income='lagged' the agent best-responds to what her neighbours gave in the
                 PREVIOUS round (adaptive expectations) instead of the current round
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import log_ndtr, logsumexp

E = 15.0
# Names of all parameters the model can have. Positive parameters are estimated
# on a log scale (log_tau, log_s, log_lam) and probabilities on a logit scale,
# so the numerical optimizer can search over all real numbers.
NAMES = ["mu", "log_tau", "log_s", "logit_phi", "g_b2", "g_b3", "g_round",
         "sigma", "log_lam", "psi", "psi1", "psi2", "psi3"]
START = dict(mu=-1.2, log_tau=0.0, log_s=0.0, logit_phi=-4.0, g_b2=0.0, g_b3=0.0,
             g_round=0.0, sigma=0.5, log_lam=-1.0, psi=0.0, psi1=0.0, psi2=0.0, psi3=0.0)
# Gauss-Hermite quadrature: 40 points used to "average over" the unknown eta_i
GHX, GHW = np.polynomial.hermite.hermgauss(40)


def _logit(v):
    return np.log(v) - np.log1p(-v)


class Model:
    """Holds the data in the form the likelihood needs, and fits the model.

    S       : decision-level data (rows with entered, i.e. not advanced, decisions)
    income  : 'current'   (full income from neighbours' contributions this round),
              'lagged'    (from neighbours' contributions observed last round), or
              'endowment' (full income ignored: W = e = 15 tokens)
    """

    def __init__(self, S, income="current"):
        S = S.copy()
        if income == "lagged":
            S = S[S["W_lag"].notna()].copy()        # round 1 has no previous round
            W = S["W_lag"].values
        elif income == "endowment":
            W = np.full(len(S), E)                  # the agent ignores the public good she receives
        else:
            W = S["W"].values
        S["sid"] = pd.factorize(S["pid"])[0]        # participant number 0,1,2,...
        self.S = S
        c = S["contribution"].values.astype(float)
        th = S["theta"].values
        # Interval for the latent contribution, translated into log odds of the share
        lo_c = np.maximum(c - 0.5, 0)
        hi_c = np.minimum(c + 0.5, E)
        self.LO = np.where(c <= 0, -np.inf, _logit(np.clip(th * lo_c / W, 1e-12, 1 - 1e-12)))
        self.HI = np.where(c >= E, np.inf, _logit(np.clip(th * hi_c / W, 1e-12, 1 - 1e-12)))
        self.Lm1 = S["Lam"].values - 1                 # Lambda - 1 at each position
        self.lth = np.log(th)                          # log price of giving
        self.cen = (S["pos"] == "center").values * 1.0
        so = S["star_order"].values
        self.cen_order = np.column_stack([self.cen * (so == k) for k in (1, 2, 3)])
        self.Xc = np.column_stack([(S["block_index"] == 2) * 1.0, (S["block_index"] == 3) * 1.0,
                                   S["block_round"].values - 3.5])
        self.sid = S["sid"].values
        self.nsub = self.sid.max() + 1
        self.allzero = S.groupby("sid")["contribution"].max().values == 0
        self.gid = S.groupby("sid")["gid"].first().values
        self.session = S.groupby("sid")["session_code"].first().values

    @staticmethod
    def _log_prob_interval(lo, hi, mu, s):
        """log P(lo < mu + error < hi) for a normal error with standard deviation s (numerically safe)."""
        zl, zh = (lo - mu) / s, (hi - mu) / s
        upper = zl > 0
        a_ = np.where(upper, -zh, zl)
        b_ = np.where(upper, -zl, zh)
        lb, la = log_ndtr(b_), log_ndtr(a_)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = lb + np.log1p(-np.exp(np.minimum(la - lb, -1e-300)))
        return np.where(np.isfinite(out), out, -700.0)

    def unpack(self, par, fix):
        """Combine the free parameters (being estimated) with the fixed ones."""
        q = dict(zip([n for n in NAMES if n not in fix], par))
        q.update(fix)
        return q

    def loglik_by_person(self, par, fix, sigma_override=None, mu_override=None):
        """Log likelihood contribution of each participant (one number per person)."""
        q = self.unpack(par, fix)
        tau = np.exp(np.clip(q["log_tau"], -6, 3))
        s = np.exp(np.clip(q["log_s"], -4, 3))
        lam = np.exp(np.clip(q["log_lam"], -30, 10))
        sig = q["sigma"] if sigma_override is None else sigma_override
        mu0 = q["mu"] if mu_override is None else mu_override
        # Mean of the latent log odds of the giving share in every decision
        mean = (mu0 + (1 - sig) * (self.lth - np.log1p(lam * self.Lm1))
                + q["psi"] * self.cen
                + self.cen_order @ np.array([q["psi1"], q["psi2"], q["psi3"]])
                + self.Xc @ np.array([q["g_b2"], q["g_b3"], q["g_round"]]))
        # Probability of each observed contribution at each of 40 possible eta values
        lp = self._log_prob_interval(self.LO[:, None], self.HI[:, None],
                                     mean[:, None] + np.sqrt(2) * tau * GHX[None, :], s)
        per_person = np.zeros((self.nsub, len(GHX)))
        np.add.at(per_person, self.sid, lp)              # add up each person's 18 decisions
        ll = logsumexp(per_person + np.log(GHW / np.sqrt(np.pi))[None, :], axis=1)
        # A small share phi of people may never give anything ("never-givers")
        phi = 1 / (1 + np.exp(-q["logit_phi"]))
        return np.logaddexp(np.log1p(-phi) + ll, np.where(self.allzero, np.log(phi), -np.inf))

    def negloglik(self, par, fix, weights=None):
        ll = self.loglik_by_person(par, fix)
        v = -(ll.sum() if weights is None else (weights * ll).sum())
        return v if np.isfinite(v) else 1e12

    def fit(self, fix, bounds=None, starts=None, weights=None):
        """Maximum likelihood: search for the parameters with the highest likelihood.

        fix    : dictionary of parameters held at given values (e.g. {'sigma': 1.0} = Cobb-Douglas)
        bounds : allowed ranges (e.g. sigma >= 0 is the domain of the CES family)
        starts : several starting points, to avoid stopping at a local maximum
        """
        free = [n for n in NAMES if n not in fix]
        best = None
        for st in (starts or [{}]):
            x0 = np.array([st.get(n, START[n]) for n in free])
            if bounds:
                r = minimize(self.negloglik, x0, args=(fix, weights), method="L-BFGS-B",
                             bounds=[bounds.get(n, (None, None)) for n in free])
            else:
                r = minimize(self.negloglik, x0, args=(fix, weights), method="BFGS",
                             options=dict(maxiter=3000, gtol=1e-6))
            if best is None or r.fun < best.fun:
                best = r
        best.q = self.unpack(best.x, fix)
        best.ll = -best.fun
        return best

    def hessian_se(self, r, fix, h=1e-4):
        """Standard errors from the curvature of the likelihood at its peak."""
        p = r.x
        k = len(p)
        H = np.zeros((k, k))
        for i in range(k):
            for j in range(i, k):
                ei, ej = np.zeros(k), np.zeros(k)
                ei[i] = h
                ej[j] = h
                H[i, j] = H[j, i] = (self.negloglik(p + ei + ej, fix) - self.negloglik(p + ei - ej, fix)
                                     - self.negloglik(p - ei + ej, fix) + self.negloglik(p - ei - ej, fix)) / (4 * h * h)
        return dict(zip([n for n in NAMES if n not in fix], np.sqrt(np.clip(np.diag(np.linalg.pinv(H)), 0, None))))


# Parameters that are switched off in the model of Chapter 2
BASE_FIX = {"log_lam": -30.0, "psi": 0.0, "psi1": 0.0, "psi2": 0.0, "psi3": 0.0}


def chibar_p(lr):
    """p-value of a likelihood-ratio test when the null value is on the boundary
    of the parameter space (e.g. sigma = 0 or lambda = 0): the statistic follows
    a 50:50 mixture of 0 and a chi-square with one degree of freedom
    (Self and Liang 1987; Andrews 2001)."""
    return float(0.5 * stats.chi2.sf(max(lr, 0), 1)) if lr > 1e-10 else 1.0


def numerical_cov(f, x, h=1e-4):
    """Covariance matrix of the estimates: inverse of the numerical Hessian of a negative log likelihood f at x."""
    k = len(x)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.zeros(k), np.zeros(k)
            ei[i], ej[j] = h, h
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h * h)
    return np.linalg.pinv(H)


def numerical_hessian_se(f, x, h=1e-4):
    """Standard errors from the numerical second derivatives of a negative log likelihood f at x."""
    k = len(x)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.zeros(k), np.zeros(k)
            ei[i], ej[j] = h, h
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h * h)
    return np.sqrt(np.clip(np.diag(np.linalg.pinv(H)), 0, None))


class LatentClassModel:
    """A finite mixture ("latent class") version of the structural model.

    Participants belong to one of K unobserved TYPES. Each type k has its own
    elasticity of substitution sigma_k and its own average intensity mu_k; the
    spread of intensity within a type (tau), the decision noise (s), the block
    and round effects and the share of never-givers are common to all types.
    The type of a person is not observed: her likelihood is the share-weighted
    average of her likelihood under each type,
        L_i = sum_k share_k * L_i(sigma_k, mu_k).
    After estimation, Bayes' rule gives the probability that each person
    belongs to each type ("posterior class membership").

    fixed_sigmas : optional list of K values (or None) to hold some sigma_k fixed,
                   e.g. [0.0, 1.0] for "Leontief types versus Cobb-Douglas types".
    """
    SHARED = ["log_tau", "log_s", "logit_phi", "g_b2", "g_b3", "g_round"]

    def __init__(self, base, K, fixed_sigmas=None):
        self.base, self.K = base, K
        self.fixed = fixed_sigmas or [None] * K
        self.fix = dict(BASE_FIX, mu=0.0, sigma=0.0)        # mu and sigma are supplied class by class
        self.n_free_sigma = sum(v is None for v in self.fixed)

    def split(self, x):
        """Turn the vector of free parameters into readable pieces."""
        n = len(self.SHARED)
        shared = x[:n]
        mus = x[n:n + self.K]
        sig_free = list(x[n + self.K:n + self.K + self.n_free_sigma])
        sigmas = [v if v is not None else sig_free.pop(0) for v in self.fixed]
        a = np.concatenate([[0.0], x[n + self.K + self.n_free_sigma:]])   # class logits (first = 0)
        shares = np.exp(a - logsumexp(a))
        return shared, np.array(mus), np.array(sigmas), shares

    def class_loglik(self, x):
        """(participants x K) matrix of log likelihoods under each type."""
        shared, mus, sigmas, _ = self.split(x)
        return np.column_stack([self.base.loglik_by_person(shared, self.fix, sigma_override=sigmas[k], mu_override=mus[k])
                                for k in range(self.K)])

    def negloglik(self, x):
        _, _, _, shares = self.split(x)
        v = -logsumexp(self.class_loglik(x) + np.log(shares)[None, :], axis=1).sum()
        return v if np.isfinite(v) else 1e12

    def fit(self, starts):
        """starts: list of dicts with keys 'mus', 'sigmas' (free ones only) and optionally 'logits'."""
        best = None
        for st in starts:
            x0 = np.concatenate([[START[n] for n in self.SHARED], st["mus"], st.get("sigmas", []),
                                 st.get("logits", [0.0] * (self.K - 1))])
            r = minimize(self.negloglik, x0, method="BFGS", options=dict(maxiter=4000, gtol=1e-5))
            if best is None or r.fun < best.fun:
                best = r
        best.ll = -best.fun
        best.parts = self.split(best.x)
        return best

    def posterior(self, x):
        """Probability that each participant belongs to each type (Bayes' rule)."""
        _, _, _, shares = self.split(x)
        L = self.class_loglik(x) + np.log(shares)[None, :]
        return np.exp(L - logsumexp(L, axis=1)[:, None])


def cluster_sandwich(ll_by_person, x, groups, h=1e-5):
    """Cluster-robust ("sandwich") covariance for a maximum-likelihood estimate.

    ll_by_person : function returning one log-likelihood value per participant at parameters x
    groups       : group label of each participant (members of a group are allowed to be correlated)
    V = H^-1 (sum over groups of score_g score_g') H^-1, where H is the Hessian of the
    total negative log likelihood and score_g the gradient of group g's log likelihood.
    """
    k = len(x)
    scores = np.zeros((len(ll_by_person(x)), k))
    for j in range(k):
        e = np.zeros(k)
        e[j] = h
        scores[:, j] = (ll_by_person(x + e) - ll_by_person(x - e)) / (2 * h)
    g = pd.factorize(np.asarray(groups))[0]
    Sg = np.zeros((g.max() + 1, k))
    np.add.at(Sg, g, scores)
    G = Sg.shape[0]
    Hinv = numerical_cov(lambda z: -ll_by_person(z).sum(), x)
    return Hinv @ (Sg.T @ Sg) @ Hinv * G / (G - 1)
