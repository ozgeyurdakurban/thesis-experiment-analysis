"""
15_measurement.py -- STEP 15: how good are the questionnaire measures of prosocial intensity?

  * RELIABILITY: Cronbach's alpha (do the items of a scale move together?)
    and the eigenvalues of the Likert correlation matrix (is it one dimension?).
  * VALIDITY: Spearman correlations of each measure (and each Likert item) with
    the person's average contribution, revealed intensity and first-round giving.
  * The four measures entered together; and ORIV (each measure instrumented by the
    average of the others), which undoes the downward bias from measurement error.
  * CEILING effects (e.g. giving the whole 100 TRY in the donation).
  * Gender differences (exploratory).

OUTPUT  outputs/logs/15_measurement.txt, outputs/results/15_measurement.json
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.sandbox.regression.gmm import IV2SLS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json

warnings.filterwarnings("ignore")
D, Q = load()
log = Log("15_measurement.txt")
R = {}
Qv = Q[Q["svy_invalid"] == 0].copy()            # valid questionnaires only
items = [f"pt_b{i}" for i in range(1, 11)]       # the ten Likert items

def cronbach_alpha(X):
    """alpha = k/(k-1) * (1 - sum of item variances / variance of the total score)."""
    X = X.dropna()
    k = X.shape[1]
    return float(k / (k - 1) * (1 - X.var(ddof=1).sum() / X.sum(axis=1).var(ddof=1)))

R["alpha"] = dict(likert=cronbach_alpha(Qv[items]), anchor=cronbach_alpha(Qv[["alt_c1", "alt_c2"]]),
                  comp4=cronbach_alpha(Qv[["z_likert", "z_anchor", "z_svo", "z_dict_share"]]),
                  comp3=cronbach_alpha(Qv[["z_likert", "z_anchor", "z_svo"]]))
eig = np.sort(np.linalg.eigvalsh(np.corrcoef(Qv[items].dropna().T.values)))[::-1]
R["likert_eig"] = eig[:3].tolist()
log("Cronbach alpha:", {k: round(v, 3) for k, v in R["alpha"].items()}, "| first eigenvalues of the Likert correlations:", np.round(eig[:3], 2))

M = ["likert", "anchor", "svo", "dict_share"]
CR = Qv[M].corr(method="spearman")
R["corr"] = CR.round(3).to_dict()
log("Spearman correlations between measures:")
log(CR.round(2).to_string())
R["ceiling"] = dict(dict_full=float((Qv["charity_d1"] == 100).mean()), svo_all_prosocial=float((Qv["svo"] == 3).mean()), likert_mean=float(Qv["likert"].mean()))

rows = []
for v in M + ["alt_c1", "alt_c2", "comp3", "comp4"] + items:
    x = Qv[[v, "c_mean", "lo_regular", "c_r1"]].dropna()
    r_c, r_lo, r_1 = stats.spearmanr(x[v], x["c_mean"]), stats.spearmanr(x[v], x["lo_regular"]), stats.spearmanr(x[v], x["c_r1"])
    rows.append(dict(measure=v, rho_c=r_c[0], p_c=r_c[1], rho_lo=r_lo[0], p_lo=r_lo[1], rho_r1=r_1[0], p_r1=r_1[1]))
T = pd.DataFrame(rows)
R["predict"] = T.to_dict("records")
log("Measure -> average contribution, revealed intensity, first round (Spearman):")
log(T.round(3).to_string())

# The four measures together (participant level, session fixed effects)
for new, old in [("z_lik", "likert"), ("z_anc", "anchor"), ("z_svo2", "svo"), ("z_dic", "dict_share")]:
    Qv[new] = (Qv[old] - Qv[old].mean()) / Qv[old].std()
x = Qv.dropna(subset=["c_mean", "z_lik", "z_anc", "z_svo2", "z_dic"]).copy()
m = smf.ols("c_mean ~ z_lik + z_anc + z_svo2 + z_dic + C(session_code)", x).fit(cov_type="cluster", cov_kwds={"groups": x["gid"]})
R["joint"] = {k: dict(coef=m.params[k], se=m.bse[k], p=m.pvalues[k]) for k in ["z_lik", "z_anc", "z_svo2", "z_dic"]}
R["joint_p"] = float(m.f_test("z_lik = 0, z_anc = 0, z_svo2 = 0, z_dic = 0").pvalue)
log("Four measures together (average contribution, session FE):", {k: "%+.3f (p %.3f)" % (v["coef"], v["p"]) for k, v in R["joint"].items()},
    "| joint p = %.4f" % R["joint_p"])

# ORIV: each measure instrumented by the average of the other three
R["oriv"] = {}
for v in ["z_lik", "z_anc", "z_svo2", "z_dic"]:
    x["inst"] = x[[o for o in ["z_lik", "z_anc", "z_svo2", "z_dic"] if o != v]].mean(axis=1)
    ols = smf.ols(f"c_mean ~ {v}", x).fit()
    iv = IV2SLS(x["c_mean"], sm.add_constant(x[[v]]), sm.add_constant(x[["inst"]])).fit()
    fs = smf.ols(f"{v} ~ inst", x).fit()
    R["oriv"][v] = dict(ols=float(ols.params[v]), iv=float(iv.params[v]), iv_se=float(iv.bse[v]), first_stage_F=float(fs.fvalue))
log("ORIV (measure instrumented by the others):",
    {k: "OLS %.3f -> IV %.3f (s.e. %.3f, F %.0f)" % (v["ols"], v["iv"], v["iv_se"], v["first_stage_F"]) for k, v in R["oriv"].items()})

# Gender (exploratory)
x2 = Qv.dropna(subset=["c_mean", "female"])
x3 = x2.dropna(subset=["z_comp3"])
mg = smf.ols("c_mean ~ female + C(session_code)", x2).fit(cov_type="cluster", cov_kwds={"groups": x2["gid"]})
mg2 = smf.ols("c_mean ~ female + z_comp3 + C(session_code)", x3).fit(cov_type="cluster", cov_kwds={"groups": x3["gid"]})
mc = smf.ols("z_comp3 ~ female", x2).fit(cov_type="HC1")
R["gender"] = dict(diff=mg.params["female"], p=mg.pvalues["female"], diff_cond=mg2.params["female"], p_cond=mg2.pvalues["female"],
                   comp_diff=mc.params["female"], comp_p=mc.pvalues["female"],
                   dict_diff=float(x2[x2["female"] == 1]["dict_share"].mean() - x2[x2["female"] == 0]["dict_share"].mean()))
log("Gender (exploratory): women - men contribution %+.3f (p %.3f); given the composite %+.3f (p %.3f); composite difference %+.3f s.d. (p %.3f); donation share difference %+.3f"
    % (mg.params["female"], mg.pvalues["female"], mg2.params["female"], mg2.pvalues["female"], mc.params["female"], mc.pvalues["female"], R["gender"]["dict_diff"]))
save_json(R, "15_measurement.json")
log.save()
