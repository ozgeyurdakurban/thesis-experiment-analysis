"""
03_h3_h4_positions_tokens.py -- STEP 3: H3 (leaf >= centre) and H4 (leaf >= regular member).

THE IDEA: in the star the leaf gets back 75% of each token she gives, the
centre only 50%, so giving is cheaper for the leaf. For every impact weight up
to 2 (H3) and every (sigma, lambda) in [0,4]^2 (H4), the model predicts that the
leaf NEVER gives fewer tokens; equality happens only at the Leontief end
(sigma = 0, lambda = 0). These are "weak inequalities": they are rejected only
if the leaf gives significantly LESS.

The centre-versus-regular comparison is not a hypothesis (its sign depends on
the parameters), but it is informative.

OUTPUT  outputs/logs/03_h3_h4_positions_tokens.txt, outputs/results/03_h3_h4.json
"""
import sys
import warnings
from pathlib import Path

from scipy import stats
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json, group_table, signflip, ttest1, wilcox, tost

warnings.filterwarnings("ignore")
D, Q = load()
D = D[D["adv_dec"] == 0].copy()   # analysis rule: only decisions entered by participants are analysed (69 recorded defaults are not choices)
log = Log("03_h3_h4_positions_tokens.txt")
R = {}
GC = group_table(D, "contribution")

# --- Group-level tests ----------------------------------------------------------
for key, a, b in [("H3_leaf_minus_centre", "periphery", "center"),
                  ("H4_leaf_minus_regular", "periphery", "regular"),
                  ("centre_minus_regular", "center", "regular")]:
    v = (GC[a] - GC[b]).dropna()
    m, p_less = signflip(v, "less")           # one-sided: is the leaf significantly BELOW?
    _, p_two = signflip(v)
    _, p_t = ttest1(v)
    p_w = wilcox(v)
    p1, lo, hi = tost(v, 1.0)
    p05, _, _ = tost(v, 0.5)
    R[key] = dict(diff=m, p_one_sided_less=p_less, p_two_sided=p_two, p_t=p_t, p_wilcoxon=p_w, tost_1=p1, tost_05=p05,
                  ci90=[lo, hi], n_positive=int((v > 0).sum()), n_negative=int((v < 0).sum()), n_groups=len(v))
    log(f"{key}: {m:+.3f} tokens; one-sided p (H1: < 0) = {p_less:.3f}; two-sided p = {p_two:.3f}; Wilcoxon p = {p_w:.3f}; "
        f"TOST +-1 p = {p1:.4f}; TOST +-0.5 p = {p05:.3f}; 90% CI [{lo:.2f}, {hi:.2f}]; positive {int((v>0).sum())} / negative {int((v<0).sum())}")

# --- Regression that controls for the period (block) effect ----------------------
m = smf.ols("contribution ~ leaf + centre + cyc + C(block_index) + block_round + partner_adv + C(pid)", D).fit(
    cov_type="cluster", cov_kwds={"groups": D["gid"]})
t_lc = m.t_test("leaf - centre = 0")
t_lr = m.t_test("leaf - 0.5*cyc = 0")          # leaf minus the average of Control and Cycle
t_cr = m.t_test("centre - 0.5*cyc = 0")
R["fixed_effects"] = dict(leaf_minus_centre=dict(coef=float(t_lc.effect[0]), se=float(t_lc.sd[0][0]), p=float(t_lc.pvalue)),
                          leaf_minus_regular=dict(coef=float(t_lr.effect[0]), se=float(t_lr.sd[0][0]), p=float(t_lr.pvalue)),
                          centre_minus_regular=dict(coef=float(t_cr.effect[0]), se=float(t_cr.sd[0][0]), p=float(t_cr.pvalue)))
log("Participant fixed effects:", {k: "%+.3f (s.e. %.3f, p %.3f)" % (v["coef"], v["se"], v["p"]) for k, v in R["fixed_effects"].items()})

# --- Does the leaf-centre gap depend on experience? -----------------------------
# The comparison is made inside the Star block, so the general decline over the
# game affects both positions equally.
S = D[D["treatment"] == "star"].groupby(["gid", "star_order", "pos"])["contribution"].mean().unstack().reset_index()
S["d"] = S["periphery"] - S["center"]
trend = smf.ols("d ~ star_order", S).fit(cov_type="HC1")
R["leaf_minus_centre_by_star_order"] = S.groupby("star_order")["d"].mean().to_dict()
R["trend"] = dict(slope=float(trend.params["star_order"]), p=float(trend.pvalues["star_order"]))
log("Leaf - centre when Star is the 1st/2nd/3rd block:", {k: round(v, 3) for k, v in R["leaf_minus_centre_by_star_order"].items()},
    "| linear trend %+.3f (p %.3f)" % (trend.params["star_order"], trend.pvalues["star_order"]))

# --- First block only (between groups, before any change of network) ------------
F = D[D["block_index"] == 1].groupby(["gid", "pos3"])["contribution"].mean().unstack()
R["first_block"] = dict(leaf=float(F["periphery"].mean()), centre=float(F["center"].mean()), regular=float(F["regular"].mean()))
log("First block:", R["first_block"])

# --- Same tests without the two groups with advanced decisions (Set 3) ----------
G3 = group_table(D[D["set3"] == 1], "contribution")
for key, a, b in [("H3_set3", "periphery", "center"), ("H4_set3", "periphery", "regular")]:
    m_, p_ = signflip((G3[a] - G3[b]).dropna().values, "less")
    R[key] = dict(diff=m_, p_one_sided_less=p_)
    log(f"{key}: {m_:+.3f}, one-sided p = {p_:.3f}")

R["decision"] = dict(H3_rejected=bool(R["H3_leaf_minus_centre"]["p_one_sided_less"] < .05),
                     H4_rejected=bool(R["H4_leaf_minus_regular"]["p_one_sided_less"] < .05))
log("\nDECISION:", R["decision"], "-> if H3 is rejected, its robustness is checked in 03b and H7 asks whether any CES member can explain it.")
save_json(R, "03_h3_h4.json")
log.save()
