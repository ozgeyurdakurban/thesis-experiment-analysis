"""
10_within_subject_validity.py -- STEP 10: is the within-subject (crossover) design valid?

Every group played all three networks, one after the other, in a randomized
order. This gives a lot of statistical power (each group is its own control), but
it can go wrong if what happened in an earlier block changes behaviour in a later
block. The standard crossover-design checks (Greenwald 1976; Charness, Gneezy and
Kuhn 2012) are run here:

  1. PERIOD effect     : do contributions fall from block 1 to block 3 (decay)?
                         Not a problem in itself, because block order is balanced.
  2. SEQUENCE effect   : do groups that met the networks in different orders give
                         different amounts overall?
  3. CARRY-OVER effect : does the network of the PREVIOUS block shift giving now?
  4. TREATMENT x PERIOD: does the network effect depend on the block in which it is met?
  5. RESTART effect    : does giving jump up when a new block starts?
  6. FIRST BLOCK ONLY  : sigma estimated from the first block, where different
                         groups saw different networks (no carry-over possible).
  7. SIGMA inside the Star block, by the block in which the Star was met.
  8. SPHERICITY (Mauchly test) for the repeated-measures comparison of networks.

HOW SIGMA IS ESTIMATED HERE (simple version, impact weight lambda = 0):
  The model says odds(giving share) = eta * p^(1 - sigma), with price p = theta.
  Comparing a leaf (theta = .25) and a regular member (theta = .5) of the same
  intensity, log odds differ by (1 - sigma) * log(.5/.25) = (1 - sigma) * log 2, so
      sigma = 1 + [logodds(leaf share) - logodds(regular share)] / log 2.

OUTPUT  outputs/logs/10_within_subject_validity.txt, outputs/results/10_validity.json
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json, LOG2

warnings.filterwarnings("ignore")
D, Q = load()
D = D[D["adv_dec"] == 0].copy()   # analysis rule: only decisions entered by participants are analysed (69 recorded defaults are not choices)
log = Log("10_within_subject_validity.txt")
R = {}
rng = np.random.default_rng(5)

# One row per group and block: the group's average contribution in that block
GB = D.groupby(["gid", "session_code", "block_order", "block_index", "treatment"])["contribution"].mean().reset_index()
GB["prev"] = GB.sort_values("block_index").groupby("gid")["treatment"].shift(1).fillna("none")   # network of the previous block

# 1. Period effect
m = smf.ols("contribution ~ C(block_index) + C(treatment) + C(gid)", GB).fit()
ft = m.f_test("C(block_index)[T.2] = 0, C(block_index)[T.3] = 0")
W = GB.pivot_table(index="gid", columns="block_index", values="contribution")
R["period"] = dict(means=GB.groupby("block_index")["contribution"].mean().to_dict(), F_p=float(ft.pvalue),
                   friedman_p=float(stats.friedmanchisquare(W[1], W[2], W[3]).pvalue))
log("Period: block means", {k: round(v, 3) for k, v in R["period"]["means"].items()},
    "| F p = %.2g, Friedman p = %.2g" % (R["period"]["F_p"], R["period"]["friedman_p"]))

# 2. Sequence effect (F test, and a permutation test that reshuffles orders within sessions)
Gm = D.groupby(["gid", "session_code", "block_order"])["contribution"].mean().reset_index()
ms = smf.ols("contribution ~ C(block_order) + C(session_code)", Gm).fit()
fs = ms.f_test([k + " = 0" for k in ms.params.index if "block_order" in k])
stat0 = ms.ess
perm = []
for _ in range(1999):
    g = Gm.copy()
    g["block_order"] = g.groupby("session_code")["block_order"].transform(lambda s: rng.permutation(s.values))
    perm.append(smf.ols("contribution ~ C(block_order) + C(session_code)", g).fit().ess)
R["sequence"] = dict(means=Gm.groupby("block_order")["contribution"].mean().to_dict(), F_p=float(fs.pvalue),
                     perm_p=float((np.array(perm) >= stat0).mean()))
log("Sequence: F test (session fixed effects) p = %.3f, permutation p = %.3f" % (R["sequence"]["F_p"], R["sequence"]["perm_p"]))

# 3. Carry-over and 4. treatment x period
mc = smf.ols("contribution ~ C(treatment) + C(block_index) + C(prev) + C(gid)", GB).fit()
ks = [k for k in mc.params.index if "prev" in k and "none" not in k]
fc = mc.f_test([k + " = 0" for k in ks])
R["carryover"] = dict(F_p=float(fc.pvalue), coefs={k: float(mc.params[k]) for k in ks})
log("Carry-over (previous block's network, group fixed effects): joint p = %.3f" % fc.pvalue,
    {k.split(".")[-1]: round(v, 3) for k, v in R["carryover"]["coefs"].items()})
mi = smf.ols("contribution ~ C(treatment) * C(block_index) + C(gid)", GB).fit()
fi = mi.f_test([k + " = 0" for k in mi.params.index if ":" in k])
R["tx_period_p"] = float(fi.pvalue)
log("Treatment x period interaction p = %.3f" % fi.pvalue)

# 5. Restart effect: round 1 of a block versus round 6 of the previous block
last = D[D["block_round"] == 6].groupby(["gid", "block_index"])["contribution"].mean()
first = D[D["block_round"] == 1].groupby(["gid", "block_index"])["contribution"].mean()
jumps = pd.DataFrame([dict(gid=g, jump=v - last[(g, b - 1)]) for (g, b), v in first.items() if b > 1])
rg = jumps.groupby("gid")["jump"].mean()
R["restart"] = dict(mean=float(rg.mean()), p=float(stats.wilcoxon(rg).pvalue))
log("Restart (jump from round 6 to round 1 of the next block): %+.3f tokens, Wilcoxon p = %.2g" % (rg.mean(), R["restart"]["p"]))

# 6. Sigma from the first block only (between groups)
R0 = D[D["adv_dec"] == 0]
F1 = R0[R0["block_index"] == 1]
def group_sums(rows):
    return rows.groupby("gid").agg(c=("contribution", "sum"), W=("W", "sum"))
leaf, regular = group_sums(F1[F1["pos"] == "periphery"]), group_sums(F1[F1["pos3"] == "regular"])
def sigma_from(l, k):
    """Pooled giving shares (theta*c/W) of leaves and regular members -> sigma at lambda = 0."""
    sl, sk = l["c"].sum() * 0.25 / l["W"].sum(), k["c"].sum() * 0.5 / k["W"].sum()
    return 1 + (np.log(sl / (1 - sl)) - np.log(sk / (1 - sk))) / LOG2, sl, sk
s0, sl, sk = sigma_from(leaf, regular)
boot = [sigma_from(leaf.sample(len(leaf), replace=True, random_state=rng.integers(1e9)),
                   regular.sample(len(regular), replace=True, random_state=rng.integers(1e9)))[0] for _ in range(2999)]
R["first_block_sigma"] = dict(sigma=float(s0), share_leaf=float(sl), share_reg=float(sk),
                              ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], n_star=len(leaf), n_reg=len(regular),
                              c_leaf=float(F1[F1["pos"] == "periphery"]["contribution"].mean()),
                              c_centre=float(F1[F1["pos"] == "center"]["contribution"].mean()),
                              c_reg=float(F1[F1["pos3"] == "regular"]["contribution"].mean()))
log("First block only: leaf share %.3f (%d groups), regular share %.3f (%d groups) -> sigma(lambda = 0) = %.3f, bootstrap 95%% [%.2f, %.2f]"
    % (sl, len(leaf), sk, len(regular), s0, *R["first_block_sigma"]["ci95"]))

# 7. Sigma inside the Star block, by Star order
St = R0[R0["treatment"] == "star"]
rows, rows2 = [], []
for so in [1, 2, 3]:
    a = St[St["star_order"] == so]
    l_, c_ = a[a["pos"] == "periphery"], a[a["pos"] == "center"]
    shl, shc = 0.25 * l_["contribution"].sum() / l_["W"].sum(), 0.5 * c_["contribution"].sum() / c_["W"].sum()
    rows.append(dict(star_order=so, sigma_LC=1 + (np.log(shl / (1 - shl)) - np.log(shc / (1 - shc))) / LOG2))  # leaf vs centre
    b = R0[R0["gid"].isin(Q[Q["star_order"] == so]["gid"].unique())]
    l_, k_ = b[b["pos"] == "periphery"], b[b["pos3"] == "regular"]
    shl, shk = 0.25 * l_["contribution"].sum() / l_["W"].sum(), 0.5 * k_["contribution"].sum() / k_["W"].sum()
    rows2.append(dict(star_order=so, sigma_LK=1 + (np.log(shl / (1 - shl)) - np.log(shk / (1 - shk))) / LOG2))  # leaf vs regular
R["sigma_LC_by_order"], R["sigma_LK_by_order"] = rows, rows2
log("Sigma from leaf vs centre inside the Star block, by Star order:", [(r["star_order"], round(r["sigma_LC"], 3)) for r in rows])
log("Sigma from leaf vs regular, by Star order (contains the period effect):", [(r["star_order"], round(r["sigma_LK"], 3)) for r in rows2])

# 8. Sphericity of the three network means (Mauchly test, Greenhouse-Geisser epsilon)
Y = D.groupby(["gid", "treatment"])["contribution"].mean().unstack()[["control", "cycle", "star"]].values
n, k = Y.shape
p = k - 1
Cm = np.array([[1, -1, 0], [1, 1, -2]], float)
Cm = Cm / np.linalg.norm(Cm, axis=1)[:, None]                  # orthonormal contrasts
S = Cm @ np.cov(Y.T) @ Cm.T
Wm = np.linalg.det(S) / (np.trace(S) / p) ** p
chi = -(n - 1 - (2 * p * p + p + 2) / (6 * p)) * np.log(Wm)
eps = np.trace(S) ** 2 / (p * np.trace(S @ S))
R["mauchly"] = dict(W=float(Wm), p=float(stats.chi2.sf(chi, p * (p + 1) / 2 - 1)), gg_eps=float(eps))
log("Mauchly W = %.3f, p = %.3f, Greenhouse-Geisser epsilon = %.3f" % (Wm, R["mauchly"]["p"], eps))
save_json(R, "10_validity.json")
log.save()
