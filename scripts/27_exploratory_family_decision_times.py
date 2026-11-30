"""
27_exploratory_family_decision_times.py -- STEP 27 (new): (a) a multiple-testing correction for the
exploratory tests about the centre's surplus, and (b) decision-time analyses.

(a) Steps 6, 11, 13 and 20 ran several exploratory tests about WHY the star
    centre gives more than the model predicts. Looking at many tests and reporting
    the "significant" ones inflates false discoveries. The whole family is
    therefore corrected with Holm (controls the chance of ANY false rejection)
    and Benjamini-Hochberg (controls the expected SHARE of false rejections).

(b) Decision times are recorded for every decision. They are a window on how
    a decision was made (Rubinstein 2007; Rand, Greene and Nowak 2012; Recalde,
    Riedl and Vesterlund 2018):
    1. Do people take longer in the Star, and longest as the centre?
       (step 9 reports this; repeated here with the surplus questions)
    2. Within a person, are slower decisions more or less generous?
    3. Is the centre's surplus concentrated in SLOW (deliberate) decisions? If the
       surplus were a strategic "lead by example" response to being observed,
       it should require deliberation; if it were an intuitive reaction to a
       salient position, it should appear in fast decisions too.
    4. First round only (before any feedback): are fast deciders more generous?
    Decision times are endogenous (a hard choice takes longer), so these results
    describe associations, not causal effects.

OUTPUT  outputs/logs/27_exploratory_family_decision_times.txt, outputs/results/27_exploratory.json
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json, read_json, holm

warnings.filterwarnings("ignore")
D, Q = load()
log = Log("27_exploratory_family_decision_times.txt")
R = {}

# --- (a) The exploratory family ---------------------------------------------------------
J6, J11, J13, J20 = read_json("06_h6.json"), read_json("11_robustness.json"), read_json("13_centre_surplus.json"), read_json("20_centre_shift_by_order.json")
family = {
    "norm transmission (centre watched as leaf -> own centre giving)": J13["norm"]["p"],
    "placebo: watched centre vs unwatched leaf": J13["norm_placebo"]["p_diff"],
    "within-block trend of the centre surplus": J13["within_block"]["p"],
    "gender difference in D1": J13["d1_female"]["p"],
    "leaf reacts to observed centre": J6["observation"]["p_observed"],
    "leaf: observed centre vs unobserved leaf": J6["observation"]["p_difference"],
    "hurdle: centre gives more when giving": J11["hurdle"]["pos_centre_p"],
    "hurdle: centre gives zero less often": J11["hurdle"]["zero_centre_p"],
    "centre shift differs by Star order": J20["p_equal_shifts"],
    "centre shift: last minus first Star block": J20["psi3_minus_psi1"]["p"],
}
keys = list(family)
p = np.array([family[k] for k in keys])
p_holm = holm(p)
order = np.argsort(p)                                      # Benjamini-Hochberg step-up
m = len(p)
bh = np.empty(m)
running = 1.0
for rank, i in reversed(list(enumerate(order, start=1))):
    running = min(running, p[i] * m / rank)
    bh[i] = running
R["family"] = {k: dict(raw=float(p[i]), holm=float(p_holm[i]), bh=float(bh[i])) for i, k in enumerate(keys)}
log("(a) Exploratory family on the centre's surplus (%d tests): raw / Holm / Benjamini-Hochberg" % m)
for k in sorted(keys, key=lambda k: family[k]):
    v = R["family"][k]
    log("   %-66s %.4f  %.4f  %.4f" % (k, v["raw"], v["holm"], v["bh"]))

# --- (b) Decision times -----------------------------------------------------------------
T = D[(D["adv_dec"] == 0) & D["ldur"].notna()].copy()
T["ldur_w"] = T["ldur"] - T.groupby("pid")["ldur"].transform("mean")          # within-person deviation
T["z_ldur_w"] = T["ldur_w"] / T["ldur_w"].std()
T["slow"] = (T["ldur"] > T.groupby("pid")["ldur"].transform("median")).astype(float)
m1 = smf.ols("ldur ~ cyc + leaf + centre + C(block_index) + block_round + C(pid)", T).fit(cov_type="cluster", cov_kwds={"groups": T["gid"]})
R["time_by_position"] = {k: dict(pct=float(np.exp(m1.params[k]) - 1), p=float(m1.pvalues[k])) for k in ["cyc", "leaf", "centre"]}
log("(b1) Decision time relative to Control:", {k: "%+.1f%% (p %.2g)" % (100 * v["pct"], v["p"]) for k, v in R["time_by_position"].items()})
m2 = smf.ols("contribution ~ z_ldur_w + leaf + centre + cyc + C(block_index) + block_round + C(pid)", T).fit(cov_type="cluster", cov_kwds={"groups": T["gid"]})
R["slow_more_generous"] = dict(coef=float(m2.params["z_ldur_w"]), se=float(m2.bse["z_ldur_w"]), p=float(m2.pvalues["z_ldur_w"]))
log("(b2) Within person, +1 s.d. of (log) decision time -> %+.3f tokens (s.e. %.3f, p %.3f)" % (m2.params["z_ldur_w"], m2.bse["z_ldur_w"], m2.pvalues["z_ldur_w"]))
St = T[T["treatment"] == "star"].copy()
m3 = smf.ols("contribution ~ centre * slow + C(block_index) + block_round + C(pid)", St).fit(cov_type="cluster", cov_kwds={"groups": St["gid"]})
V = m3.cov_params()
fast = m3.params["centre"]
slow = m3.params["centre"] + m3.params["centre:slow"]
se_slow = float(np.sqrt(V.loc["centre", "centre"] + V.loc["centre:slow", "centre:slow"] + 2 * V.loc["centre", "centre:slow"]))
R["surplus_by_speed"] = dict(fast=float(fast), se_fast=float(m3.bse["centre"]), slow=float(slow), se_slow=se_slow,
                             p_difference=float(m3.pvalues["centre:slow"]))
log("(b3) Centre - leaf (within person, Star block): fast decisions %+.3f (s.e. %.3f), slow decisions %+.3f (s.e. %.3f); difference p %.3f"
    % (fast, m3.bse["centre"], slow, se_slow, m3.pvalues["centre:slow"]))
F = T[T["round_number"] == 1].copy()
F["z_ldur"] = (F["ldur"] - F["ldur"].mean()) / F["ldur"].std()
m4 = smf.ols("contribution ~ z_ldur + leaf + centre + cyc + C(session_code)", F).fit(cov_type="cluster", cov_kwds={"groups": F["gid"]})
R["first_round"] = dict(coef=float(m4.params["z_ldur"]), se=float(m4.bse["z_ldur"]), p=float(m4.pvalues["z_ldur"]), n=int(len(F)))
log("(b4) First round: +1 s.d. of (log) decision time -> %+.3f tokens (s.e. %.3f, p %.3f), n = %d"
    % (m4.params["z_ldur"], m4.bse["z_ldur"], m4.pvalues["z_ldur"], len(F)))
save_json(R, "27_exploratory.json")
log.save()
