"""
28_likert_factor_structure.py -- STEP 28 (new): the factor structure of the Likert scale, and a direct
check of the "visibility" explanation of the centre's surplus.

THE TEN LIKERT ITEMS (7-point agreement scale; translated from Turkish)
  B1  Helping others gives me personal satisfaction.
  B2  I can give up my own gain if it benefits someone else.
  B3  When I see people in need, I want to help.
  B4  Helping without expecting anything in return is important to me.
  B5  I try to decide by taking others' situation into account.
  B6  Whether my help is noticed or not does not matter to me.
  B7  Behaviour that raises social welfare is worth more than individual gain.
  B8  I cannot stay indifferent when I see someone in difficulty.
  B9  Helping others is a moral responsibility.
  B10 When my interest conflicts with others', I look for a compromise.

Step 15 found a first eigenvalue of 4.38 and a second just above 1, so the scale
may have more than one dimension. Following the measurement appendix:
  * Kaiser-Meyer-Olkin (KMO) adequacy and Bartlett's test of sphericity;
  * Horn's (1965) parallel analysis: keep factors whose eigenvalue exceeds the
    95th percentile of eigenvalues from random data of the same size;
  * maximum-likelihood factor analysis with 1 and 2 factors; with 2 factors an
    oblique (promax) rotation, so the factors may be correlated;
  * H1 re-estimated with the factor scores in place of the composite.

VISIBILITY CHECK. Step 13 suggested that the centre gives more because she is the
only player whose contribution others can see. Item B6 asks directly whether
being noticed matters. If visibility drives the surplus, people who say being
noticed does NOT matter (high B6) should show a SMALLER centre surplus.

OUTPUT  outputs/logs/28_likert_factor_structure.txt, outputs/results/28_likert_factors.json
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import FactorAnalysis
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json

warnings.filterwarnings("ignore")
D, Q = load()
D = D[D["adv_dec"] == 0].copy()   # analysis rule: only decisions entered by participants are analysed (69 recorded defaults are not choices)
log = Log("28_likert_factor_structure.txt")
R = {}
items = [f"pt_b{i}" for i in range(1, 11)]
Qv = Q[Q["svy_invalid"] == 0].dropna(subset=items).copy()
Xi = Qv[items].values.astype(float)
n, p = Xi.shape
Cm = np.corrcoef(Xi.T)

# --- Adequacy: KMO and Bartlett ------------------------------------------------------------
Ci = np.linalg.inv(Cm)
partial = -Ci / np.sqrt(np.outer(np.diag(Ci), np.diag(Ci)))      # partial correlations
off = ~np.eye(p, dtype=bool)
R["KMO"] = float((Cm[off] ** 2).sum() / ((Cm[off] ** 2).sum() + (partial[off] ** 2).sum()))
chi2 = -(n - 1 - (2 * p + 5) / 6) * np.log(np.linalg.det(Cm))
R["bartlett"] = dict(chi2=float(chi2), df=int(p * (p - 1) / 2), p=float(stats.chi2.sf(chi2, p * (p - 1) / 2)))
log("KMO = %.3f (above 0.8 = meritorious); Bartlett chi2 = %.1f, df = %d, p = %.2g" % (R["KMO"], chi2, R["bartlett"]["df"], R["bartlett"]["p"]))

# --- Parallel analysis ----------------------------------------------------------------------
eig = np.sort(np.linalg.eigvalsh(Cm))[::-1]
rng = np.random.default_rng(28)
rand = np.array([np.sort(np.linalg.eigvalsh(np.corrcoef(rng.standard_normal((n, p)).T)))[::-1] for _ in range(1000)])
thr = np.percentile(rand, 95, axis=0)
R["eigenvalues"], R["parallel_95"] = eig.tolist(), thr.tolist()
R["n_factors_parallel"] = int(np.argmax(eig <= thr)) if (eig <= thr).any() else p
log("Eigenvalues:", np.round(eig[:4], 3), "| random-data 95th percentiles:", np.round(thr[:4], 3),
    "-> factors retained by parallel analysis:", R["n_factors_parallel"])

# --- Factor analysis ------------------------------------------------------------------------
Z = (Xi - Xi.mean(0)) / Xi.std(0, ddof=1)

def promax(L, power=4):
    """Promax rotation (Hendrickson and White 1964): start from varimax, then allow correlated factors."""
    # varimax
    k = L.shape[1]
    Rm = np.eye(k)
    for _ in range(500):
        Lr = L @ Rm
        u, s, vt = np.linalg.svd(L.T @ (Lr ** 3 - Lr @ np.diag((Lr ** 2).sum(0)) / L.shape[0]))
        Rm_new = u @ vt
        if np.abs(Rm_new - Rm).max() < 1e-8:
            break
        Rm = Rm_new
    V = L @ Rm
    target = np.sign(V) * np.abs(V) ** power
    T = np.linalg.lstsq(V, target, rcond=None)[0]
    T = T * np.sqrt(np.diag(np.linalg.inv(T.T @ T)))[None, :]     # rescale so that factor variances are 1
    pattern = V @ T
    phi = np.linalg.inv(T.T @ T)                                  # factor correlation matrix
    return pattern, phi

fa1 = FactorAnalysis(n_components=1).fit(Z)
L1 = fa1.components_.T * np.sign(fa1.components_.sum())
fa2 = FactorAnalysis(n_components=2).fit(Z)
L2, phi = promax(fa2.components_.T)
L2 = L2 * np.sign(L2.sum(0))[None, :]
order = np.argsort(-np.abs(L2).sum(0))
L2 = L2[:, order]
R["loadings_1f"] = dict(zip(items, L1[:, 0].round(3)))
R["loadings_2f_promax"] = {it: L2[i].round(3).tolist() for i, it in enumerate(items)}
R["factor_correlation"] = float(phi[0, 1])
log("One factor, loadings:", R["loadings_1f"])
log("Two factors (promax pattern loadings; factor correlation %.2f):" % phi[0, 1])
for i, it in enumerate(items):
    log("   %-6s %+.2f  %+.2f" % (it, L2[i, 0], L2[i, 1]))
# likelihood comparison of 1 vs 2 factors (scikit-learn reports the average log likelihood)
ll1, ll2 = fa1.score(Z) * n, fa2.score(Z) * n
R["LR_2_vs_1"] = dict(LR=float(2 * (ll2 - ll1)), df=p - 1, p=float(stats.chi2.sf(2 * (ll2 - ll1), p - 1)))
log("Likelihood ratio, 2 vs 1 factor: %.1f (df %d, p %.2g)" % (R["LR_2_vs_1"]["LR"], p - 1, R["LR_2_vs_1"]["p"]))

# Factor scores: each item is assigned to the factor where it loads most (simple sum scores, standardized)
assign = np.argmax(np.abs(L2), axis=1)
for f in (0, 1):
    cols = [items[i] for i in range(p) if assign[i] == f]
    Qv[f"F{f + 1}"] = Qv[cols].mean(axis=1)
    Qv[f"F{f + 1}"] = (Qv[f"F{f + 1}"] - Qv[f"F{f + 1}"].mean()) / Qv[f"F{f + 1}"].std()
    R[f"F{f + 1}_items"] = cols
log("Factor 1 items:", R["F1_items"], "| Factor 2 items:", R["F2_items"])

# --- H1 with factor scores ---------------------------------------------------------------------
DD = D.merge(Qv[["pid", "F1", "F2"]], on="pid").dropna(subset=["F1", "F2"])
m = smf.ols("contribution ~ F1 + F2 + leaf + centre + cyc + partner_adv + C(block_index) + block_round + C(session_code)", DD).fit(
    cov_type="cluster", cov_kwds={"groups": DD["gid"]})
R["H1_factors"] = {k: dict(coef=m.params[k], se=m.bse[k], p=m.pvalues[k]) for k in ["F1", "F2"]}
log("H1 with factor scores (+1 s.d.):", {k: "%+.3f (s.e. %.3f, p %.4f)" % (v["coef"], v["se"], v["p"]) for k, v in R["H1_factors"].items()})

# --- Visibility check with item B6 ---------------------------------------------------------------
S = D[(D["treatment"] == "star") & (D["adv_dec"] == 0)].drop(columns=items).merge(
    Qv[["pid", "pt_b6", "F1", "F2"]], on="pid")
S["b6_high"] = (S["pt_b6"] >= S["pt_b6"].median()).astype(float)
S["z_b6"] = (S["pt_b6"] - Qv["pt_b6"].mean()) / Qv["pt_b6"].std()
mv = smf.ols("contribution ~ centre + centre:z_b6 + C(block_index) + block_round + C(pid)", S).fit(cov_type="cluster", cov_kwds={"groups": S["gid"]})
R["visibility_b6"] = dict(centre_surplus=float(mv.params["centre"]), interaction=float(mv.params["centre:z_b6"]),
                          se=float(mv.bse["centre:z_b6"]), p=float(mv.pvalues["centre:z_b6"]))
log("Centre - leaf (within person) %.3f; change per +1 s.d. of B6 ('being noticed does not matter') %+.3f (s.e. %.3f, p %.3f)"
    % (mv.params["centre"], mv.params["centre:z_b6"], mv.bse["centre:z_b6"], mv.pvalues["centre:z_b6"]))
by = S.groupby(["b6_high", "pos"])["contribution"].mean().unstack()
R["visibility_b6_table"] = {str(int(k)): v for k, v in by.to_dict("index").items()}
log("Mean Star contribution by B6 (0 = below median, 1 = at/above):")
log(by.round(3).to_string())
Ad = Q[["pid", "gid", "lo_center", "lo_regular"]].merge(Qv[["pid", "pt_b6"]], on="pid").dropna()
Ad["d1"] = Ad["lo_center"] - Ad["lo_regular"]
md = smf.ols("d1 ~ pt_b6", Ad).fit(cov_type="cluster", cov_kwds={"groups": Ad["gid"]})
R["visibility_b6_D1"] = dict(coef=float(md.params["pt_b6"]), p=float(md.pvalues["pt_b6"]), n=int(len(Ad)))
log("Person-level D1 on B6: %+.3f per scale point (p %.3f), n = %d" % (md.params["pt_b6"], md.pvalues["pt_b6"], len(Ad)))
save_json(R, "28_likert_factors.json")
log.save()
