"""
19_income_expectations_structural.py -- STEP 19 (new): which "full income" do participants respond to?

WHY: in the model, a participant's giving share is a share of her FULL income
W = e + (benefit from her neighbours' contributions). In a Nash equilibrium she
knows what her neighbours give in the same round. In the laboratory she cannot:
she only learns it after the round. Three versions of W are therefore compared:

  current   : W from neighbours' contributions in the SAME round
              (equilibrium / rational expectations; the version used in step 5)
  lagged    : W from neighbours' contributions in the PREVIOUS round
              (adaptive expectations: "they will give what they gave last time")
  endowment : W = e = 15 tokens (the spillover from others is ignored)

All three are estimated on exactly the same decisions (rounds 2-6 of each block,
where last round's neighbours are the same people in the same network), so their
likelihoods can be compared directly. Because the models are NOT nested (none is
a special case of another), the comparison uses the Vuong (1989) test: is the
average per-person log-likelihood difference significantly different from zero?
We also cluster the test at the group level.

For each version we also re-estimate sigma, to see whether the location in the
CES family depends on the expectation assumption.

OUTPUT  outputs/logs/19_income_expectations.txt, outputs/results/19_income_expectations.json
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json
from src.structural import Model, BASE_FIX, chibar_p

warnings.filterwarnings("ignore")
D, Q = load()
D = D[D["adv_dec"] == 0].copy()   # analysis rule: only decisions entered by participants are analysed (69 recorded defaults are not choices)
log = Log("19_income_expectations.txt")
R = {}
S = D[(D["adv_dec"] == 0) & (D["lag_same_block"] == 1)].copy()   # same decisions for all three
fits, ll_person, models = {}, {}, {}
for income in ["current", "lagged", "endowment"]:
    M = Model(S, income=income)
    f = M.fit(BASE_FIX, starts=[{"sigma": 0.0}, {"sigma": 0.6}])
    f_cd = M.fit(dict(BASE_FIX, sigma=1.0))
    f_le = M.fit(dict(BASE_FIX, sigma=0.0))
    se = M.hessian_se(f, BASE_FIX)
    fits[income], models[income] = f, M
    ll_person[income] = M.loglik_by_person(f.x, BASE_FIX)
    R[income] = dict(sigma=f.q["sigma"], se_sigma=se["sigma"], loglik=f.ll, loglik_cd=f_cd.ll, loglik_leontief=f_le.ll,
                     LR_sigma1=2 * (f.ll - f_cd.ll), LR_sigma0=2 * (f.ll - f_le.ll), n_decisions=len(M.S), n_people=int(M.nsub))
    log("%-9s: sigma %.3f (s.e. %.3f); logL %.2f | LR vs Cobb-Douglas %.1f | LR vs Leontief %.2f | %d decisions"
        % (income, f.q["sigma"], se["sigma"], f.ll, R[income]["LR_sigma1"], R[income]["LR_sigma0"], len(M.S)))

# --- Vuong tests ------------------------------------------------------------------------
gid = models["current"].gid
R["vuong"] = {}
for a, b in [("current", "lagged"), ("current", "endowment"), ("lagged", "endowment")]:
    m = ll_person[a] - ll_person[b]                       # positive values favour model a
    z = np.sqrt(len(m)) * m.mean() / m.std(ddof=1)
    mg = pd.Series(m).groupby(gid).sum()                  # group-level version (members are not independent)
    t_g = stats.ttest_1samp(mg, 0)
    R["vuong"][f"{a}_vs_{b}"] = dict(diff_total=float(m.sum()), z=float(z), p=float(2 * stats.norm.sf(abs(z))),
                                     t_group=float(t_g.statistic), p_group=float(t_g.pvalue),
                                     share_people_favouring_a=float((m > 0).mean()))
    log("Vuong %s vs %s: total logL difference %+.1f, z = %.2f (p %.3g); group-clustered t = %.2f (p %.3g); %.0f%% of people fit better with %s"
        % (a, b, m.sum(), z, R["vuong"][f"{a}_vs_{b}"]["p"], t_g.statistic, t_g.pvalue, 100 * (m > 0).mean(), a))
save_json(R, "19_income_expectations.json")
log.save()
