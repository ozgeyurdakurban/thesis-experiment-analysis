"""
16_composite_robustness.py -- STEP 16: does the H1 result depend on how the questionnaire
composite is built?

Variants of the intensity index:
  comp4 / comp3 : average of four (or three, without the donation) standardized measures
  pc1           : the first principal component of the four measures
  loo_*         : leave-one-out composites (each measure dropped in turn)
For each, the H1 regression is re-run:
  contribution ~ index + position + block + round + advanced-decision dummies + session FE,
with standard errors clustered by group.

OUTPUT  outputs/logs/16_composite_robustness.txt, outputs/results/16_composite.json
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json

warnings.filterwarnings("ignore")
D, Q = load()
D = D[D["adv_dec"] == 0].copy()   # analysis rule: only decisions entered by participants are analysed (69 recorded defaults are not choices)
log = Log("16_composite_robustness.txt")
R = {}
Qv = Q[Q["svy_invalid"] == 0].copy()
channels = ["z_likert", "z_anchor", "z_svo", "z_dict_share"]

# First principal component: the weighted average of the four channels that keeps most of their common variation
X = Qv[channels].dropna()
w, v = np.linalg.eigh(np.corrcoef(X.T.values))
loadings = v[:, -1] * np.sign(v[:, -1].sum())          # sign chosen so that loadings are positive
Qv.loc[X.index, "pc1"] = X.values @ loadings
R["pc1_loadings"] = dict(zip(channels, loadings.round(3)))
R["pc1_share"] = float(w[-1] / w.sum())
for c in channels:
    Qv["loo_" + c] = Qv[[k for k in channels if k != c]].mean(axis=1)

for variant in ["comp4", "comp3", "pc1"] + ["loo_" + c for c in channels]:
    Qv["zz"] = (Qv[variant] - Qv[variant].mean()) / Qv[variant].std()
    d = D.merge(Qv[["pid", "zz"]], on="pid").dropna(subset=["zz"])
    m = smf.ols("contribution ~ zz + leaf + centre + cyc + partner_adv + C(block_index) + block_round + C(session_code)", d).fit(
        cov_type="cluster", cov_kwds={"groups": d["gid"]})
    R[variant] = dict(coef=m.params["zz"], se=m.bse["zz"], p=m.pvalues["zz"])
    log("%-18s +1 s.d.: %+.3f (s.e. %.3f, p %.4f)" % (variant, m.params["zz"], m.bse["zz"], m.pvalues["zz"]))
log("PC1 loadings:", R["pc1_loadings"], "| share of variance explained %.3f" % R["pc1_share"])
save_json(R, "16_composite.json")
log.save()
