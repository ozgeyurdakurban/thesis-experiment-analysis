"""
11_robustness_multiple_testing.py -- STEP 11: robustness checks and corrections for multiple testing.

WHY CORRECT FOR MULTIPLE TESTING? If we run seven tests at the 5% level, the
chance that at least one of them "rejects" by pure luck is much larger than 5%.
Two standard corrections are used:
  * HOLM (1979): sort the p-values, multiply the smallest by 7, the next by 6, ...
  * WESTFALL-YOUNG step-down: the same idea, but the critical values come from
    the joint randomization distribution of all the tests, so correlation between
    the tests is taken into account (less conservative than Holm).

PARTS
  (a) the family of seven model-rejecting tests (H1 ... H7), and the family of
      eight group-level position/network differences;
  (b) the main log-odds moments without the groups in which a participant made an
      "advanced decision" (set 3);
  (c) leave-one-session-out estimates, and sigma session by session;
  (d) a hurdle model: (i) the probability of giving zero, (ii) the amount given
      when it is positive;
  (e) distribution-wide tests (Kolmogorov-Smirnov, Wilcoxon) on participant means;
  (f) does the individual sigma_i vary with gender, field of study, intensity, risk?

Reads results of steps 2, 3, 4, 6, 7 and 8 from outputs/results/.
OUTPUT  outputs/logs/11_robustness.txt, outputs/results/11_robustness.json
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.common import load, Log, save_json, read_json, signflip, holm, group_table, LOG2

warnings.filterwarnings("ignore")
D, Q = load()
D = D[D["adv_dec"] == 0].copy()   # analysis rule: only decisions entered by participants are analysed (69 recorded defaults are not choices)
log = Log("11_robustness.txt")
R = {}
J = {k: read_json(f) for k, f in [("02", "02_h2.json"), ("03", "03_h3_h4.json"), ("04", "04_h7.json"),
                                  ("06", "06_h6.json"), ("07", "07_h1.json"), ("08", "08_h5.json")]}

# --- (a) Seven model-rejecting tests ---------------------------------------------
# For H1, H5 and H6 the model is rejected only by an effect in the WRONG direction,
# so the relevant one-sided p-value is P(effect < 0).
fam = {"H1 (composite; reject if effect < 0)": 1 - J["07"]["own"]["z_comp3"]["p"] / 2,
       "H2 (Control = Cycle; two-sided)": J["02"]["tokens"]["p_signflip"],
       "H3 (leaf >= centre; reject if < 0)": J["03"]["H3_leaf_minus_centre"]["p_one_sided_less"],
       "H4 (leaf >= regular; reject if < 0)": J["03"]["H4_leaf_minus_regular"]["p_one_sided_less"],
       "H5 (slope; reject if < 0)": 1 - stats.norm.sf(J["08"]["ols"]["lo_regular"]["slope"] / J["08"]["ols"]["lo_regular"]["slope_se"]),
       "H6 (slope; reject if < 0)": 1 - stats.norm.sf(J["06"]["within_block"]["fixed_effects"] / J["06"]["within_block"]["fe_se"]),
       "H7 (model set; IUT)": J["04"]["intersection_union"]["p"]}
adj = holm(list(fam.values()))
R["holm7"] = {k: dict(raw=float(v), holm=float(a)) for (k, v), a in zip(fam.items(), adj)}
log("(a) Seven model-rejecting tests, Holm-adjusted:")
for k, v in R["holm7"].items():
    log("   %-38s raw p = %.4f   Holm p = %.4f" % (k, v["raw"], v["holm"]))
fam2 = dict(fam)
fam2["H7 (model set; IUT)"] = J["04"]["distance_test"]["p"]          # alternative: the distance (J) test
adj2 = holm(list(fam2.values()))
R["holm7_Jtest"] = {k: dict(raw=float(v), holm=float(a)) for (k, v), a in zip(fam2.items(), adj2)}
log("   (with the J test for H7, p = %.4f, Holm p = %.4f)" % (J["04"]["distance_test"]["p"], R["holm7_Jtest"]["H7 (model set; IUT)"]["holm"]))

# --- (a) Westfall-Young for eight group-level differences --------------------------
R0 = D[D["adv_dec"] == 0]
GC, GS = group_table(D, "contribution"), group_table(R0, "share")
V = pd.DataFrame({"tok_cyc_con": GC["cycle"] - GC["control"], "tok_leaf_cen": GC["periphery"] - GC["center"],
                  "tok_leaf_reg": GC["periphery"] - GC["regular"], "tok_cen_reg": GC["center"] - GC["regular"],
                  "sh_cyc_con": GS["cycle"] - GS["control"], "sh_leaf_cen": GS["periphery"] - GS["center"],
                  "sh_leaf_reg": GS["periphery"] - GS["regular"], "sh_cen_reg": GS["center"] - GS["regular"]}).dropna()
X = V.values
n = len(X)
t_obs = np.abs(X.mean(0) / (X.std(0, ddof=1) / np.sqrt(n)))
p_raw = np.array([signflip(X[:, j])[1] for j in range(X.shape[1])])
rng = np.random.default_rng(11)
B = 20000
T = np.empty((B, X.shape[1]))
for b in range(B):
    s = rng.choice([-1, 1], size=(n, 1))       # flip ALL eight differences of a group together
    Y = X * s
    T[b] = np.abs(Y.mean(0) / (Y.std(0, ddof=1) / np.sqrt(n)))
order = np.argsort(-t_obs)
p_wy = np.empty(len(t_obs))
running = 0
for k, j in enumerate(order):
    running = max(running, (T[:, order[k:]].max(1) >= t_obs[j]).mean())
    p_wy[j] = running
p_holm = holm(p_raw)
R["wy"] = {c: dict(mean=float(X[:, j].mean()), raw=float(p_raw[j]), holm=float(p_holm[j]), wy=float(p_wy[j])) for j, c in enumerate(V.columns)}
log("(a) Group-level differences (%d groups): mean / raw / Holm / Westfall-Young" % n)
for c, v in R["wy"].items():
    log("   %-14s %+.4f  %.4f  %.4f  %.4f" % (c, v["mean"], v["raw"], v["holm"], v["wy"]))

# --- (b) Set 3: groups with no advanced decision --------------------------------------
x = R0[R0["set3"] == 1]
never_gives = x.groupby("pid")["contribution"].max().loc[lambda s: s == 0].index
x = x[~x["pid"].isin(never_gives)]          # within-person comparisons need some variation
fl = smf.glm("share ~ leaf + centre + cyc + C(block_index) + block_round + C(pid)", x,
             family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": x["gid"]})
names = list(fl.params.index)
L = np.zeros((2, len(names)))
L[0, names.index("centre")], L[0, names.index("cyc")] = 1, -0.5      # D1 = centre - average(Control, Cycle)
L[1, names.index("leaf")], L[1, names.index("cyc")] = 1, -0.5        # D2 = leaf - average(Control, Cycle)
d = L @ fl.params.values
se = np.sqrt(np.diag(L @ fl.cov_params().values @ L.T))
R["set3"] = dict(D1=d[0], se_D1=se[0], D2=d[1], se_D2=se[1], sigma=1 + d[1] / LOG2, n=int(x["pid"].nunique()))
log("(b) Set 3: D1 = %.3f (%.3f), D2 = %.3f (%.3f), sigma(lambda = 0) = %.3f, n = %d" % (d[0], se[0], d[1], se[1], 1 + d[1] / LOG2, x["pid"].nunique()))

# --- (c) Leave one session out ---------------------------------------------------------
A = pd.read_pickle(config.DERIVED / "participant_log_odds.pkl")
A["sess"] = A["gid"].str.split("_").str[0]
jk = []
for s in A["sess"].unique():
    a = A[A["sess"] != s].groupby("gid")[["d1", "d2"]].mean().mean()
    jk.append(dict(sess=s, d1=a["d1"], d2=a["d2"], sigma=1 + a["d2"] / LOG2))
jk = pd.DataFrame(jk)
R["loso"] = dict(sigma_min=float(jk["sigma"].min()), sigma_max=float(jk["sigma"].max()), d1_min=float(jk["d1"].min()), d1_max=float(jk["d1"].max()))
log("(c) Leave one session out: sigma [%.3f, %.3f], D1 [%.3f, %.3f]" % (jk["sigma"].min(), jk["sigma"].max(), jk["d1"].min(), jk["d1"].max()))
by_session = A.groupby("sess").apply(lambda a: pd.Series({"sigma": 1 + a.groupby("gid")["d2"].mean().mean() / LOG2,
                                                          "n_groups": a["gid"].nunique(),
                                                          "leaf_below": (a.groupby("gid")["d2"].mean() < 0).mean()}))
R["by_session"] = by_session.to_dict("index")
log("    sigma by session:", by_session["sigma"].round(2).to_dict())

# --- (d) Hurdle model -----------------------------------------------------------------
h1 = smf.logit("zero ~ leaf + centre + cyc + C(block_index) + block_round + C(session_code)", R0).fit(
    disp=0, cov_type="cluster", cov_kwds={"groups": R0["gid"]})
positive = R0[R0["contribution"] > 0]
h2 = smf.ols("contribution ~ leaf + centre + cyc + C(block_index) + block_round + C(pid)", positive).fit(
    cov_type="cluster", cov_kwds={"groups": positive["gid"]})
mm = h1.get_margeff().summary_frame()          # marginal effects on the probability of giving zero
R["hurdle"] = dict(zero_leaf=float(mm.loc["leaf", "dy/dx"]), zero_leaf_p=float(mm.loc["leaf", "Pr(>|z|)"]),
                   zero_centre=float(mm.loc["centre", "dy/dx"]), zero_centre_p=float(mm.loc["centre", "Pr(>|z|)"]),
                   pos_leaf=h2.params["leaf"], pos_leaf_p=h2.pvalues["leaf"], pos_centre=h2.params["centre"], pos_centre_p=h2.pvalues["centre"])
log("(d) Hurdle: P(zero) leaf %+.3f (p %.2f), centre %+.3f (p %.2f); amount when positive: leaf %+.3f (p %.2f), centre %+.3f (p %.3f)"
    % (R["hurdle"]["zero_leaf"], R["hurdle"]["zero_leaf_p"], R["hurdle"]["zero_centre"], R["hurdle"]["zero_centre_p"],
       h2.params["leaf"], h2.pvalues["leaf"], h2.params["centre"], h2.pvalues["centre"]))

# --- (e) Distribution-wide tests --------------------------------------------------------
R["distribution"] = {}
for a, b in [("c_periphery", "c_center"), ("c_periphery", "c_regular"), ("c_cycle", "c_control"), ("c_center", "c_regular")]:
    x_ = Q[[a, b]].dropna()
    R["distribution"][a + "~" + b] = dict(ks=float(stats.ks_2samp(x_[a], x_[b]).pvalue),
                                          wilcoxon=float(stats.wilcoxon(x_[a] - x_[b]).pvalue),
                                          median_diff=float((x_[a] - x_[b]).median()))
log("(e) Distribution tests on participant means:", {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in R["distribution"].items()})

# --- (f) Individual sigma_i and demographics ----------------------------------------------
A2 = A.merge(Q[["pid", "female", "stem", "hass", "z_comp3", "risk"]], on="pid").dropna(subset=["sigma_i", "female", "stem", "hass", "z_comp3", "risk"])
mh = smf.ols("sigma_i ~ female + stem + hass + z_comp3 + risk", A2).fit(cov_type="cluster", cov_kwds={"groups": A2["gid"]})
R["heterogeneity"] = {k: dict(coef=mh.params[k], se=mh.bse[k], p=mh.pvalues[k]) for k in ["female", "stem", "hass", "z_comp3", "risk"]}
log("(f) sigma_i on demographics:", {k: "%+.3f (p %.2f)" % (v["coef"], v["p"]) for k, v in R["heterogeneity"].items()})
save_json(R, "11_robustness.json")
log.save()
