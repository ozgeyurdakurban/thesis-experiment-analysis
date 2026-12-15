"""
02_h2_control_vs_cycle.py -- STEP 2: hypothesis H2 (Control = Cycle).

THE IDEA: with three players a ring (cycle) is the same network as "everyone is
connected to everyone" (complete network). The two blocks differ only in how
the network is described and drawn on the screen. The model therefore predicts
identical behaviour, whatever the preference parameters.

DECISION RULE FOR THE NEXT STEPS: if H2 is not rejected and the difference is
within +-1 token, Control and Cycle are pooled into one "regular member"
position (their average) in all later comparisons.

OUTPUT  outputs/logs/02_h2_control_vs_cycle.txt, outputs/results/02_h2.json
"""
import sys
import warnings
from pathlib import Path

import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json, group_table, signflip, ttest1, wilcox, tost, wild_boot_p

warnings.filterwarnings("ignore")
D, Q = load()
D = D[D["adv_dec"] == 0].copy()   # analysis rule: only decisions entered by participants are analysed (69 recorded defaults are not choices)
R0 = D[D["adv_dec"] == 0]
log = Log("02_h2_control_vs_cycle.txt")
R = {}

# --- Group-level comparison: one difference per group ---------------------------
for name, G, wide, narrow in [("tokens", group_table(D, "contribution"), 1.0, 0.5),
                              ("share", group_table(R0, "share"), 0.02, 0.01)]:
    d = (G["cycle"] - G["control"]).dropna()          # Cycle minus Control, per group
    m, p = signflip(d)
    _, p_t = ttest1(d)
    p_w = wilcox(d)
    p_wide, lo, hi = tost(d, wide)                    # equivalence within +-1 token
    p_narrow, _, _ = tost(d, narrow)                  # equivalence within +-0.5 token
    R[name] = dict(diff=m, p_signflip=p, p_t=p_t, p_wilcoxon=p_w, tost_wide=p_wide, tost_narrow=p_narrow,
                   ci90=[lo, hi], n_positive=int((d > 0).sum()), n_negative=int((d < 0).sum()), n_groups=len(d))
    log(f"{name}: Cycle - Control = {m:+.4f}; randomization p={p:.3f}; t-test p={p_t:.3f}; Wilcoxon p={p_w:.3f}; "
        f"TOST (wide) p={p_wide:.4f}; TOST (narrow) p={p_narrow:.4f}; 90% CI [{lo:.3f}, {hi:.3f}]")

# --- Regression with participant fixed effects ----------------------------------
# A "fixed effect" for each participant removes everything constant about her
# (her generosity, her understanding...), so only her own change between the
# two blocks is used. Block and round indicators absorb the decline over time.
X = D[D["treatment"] != "star"].copy()
m = smf.ols("contribution ~ cyc + C(block_index) + block_round + partner_adv + C(pid)", X).fit(
    cov_type="cluster", cov_kwds={"groups": X["gid"]})
R["fixed_effects"] = dict(coef=m.params["cyc"], se=m.bse["cyc"], p=m.pvalues["cyc"])
log("Participant fixed effects: Cycle %+.3f (s.e. %.3f, p %.3f)" % (m.params["cyc"], m.bse["cyc"], m.pvalues["cyc"]))
p_wild, _ = wild_boot_p("contribution ~ cyc + C(block_index) + block_round + partner_adv + C(session_code)", X, "cyc")
R["wild_bootstrap_p"] = p_wild
log("Wild cluster bootstrap p = %.3f" % p_wild)

# --- First block only: a clean comparison between groups -------------------------
F = (D[(D["block_index"] == 1) & (D["treatment"] != "star")].groupby("gid")
     .agg(c=("contribution", "mean"), t=("treatment", "first"), s=("session_code", "first")).reset_index())
R["first_block"] = dict(cycle=float(F[F["t"] == "cycle"]["c"].mean()), control=float(F[F["t"] == "control"]["c"].mean()),
                        mann_whitney_p=float(stats.mannwhitneyu(F[F["t"] == "cycle"]["c"], F[F["t"] == "control"]["c"]).pvalue))
log("First block only:", R["first_block"])

# --- Does the order of the two blocks matter? (the period effect) ----------------
GC = group_table(D, "contribution")
order = D[D["treatment"] != "star"].groupby(["gid", "treatment"])["block_index"].first().unstack()
dd = (GC["cycle"] - GC["control"]).rename("d").to_frame().join((order["cycle"] < order["control"]).rename("cycle_first"))
mo = smf.ols("d ~ cycle_first", dd.reset_index()).fit(cov_type="HC1")
R["by_order"] = {str(k): float(v) for k, v in dd.groupby("cycle_first")["d"].mean().items()}
R["order_effect"] = dict(coef=float(mo.params.iloc[1]), p=float(mo.pvalues.iloc[1]))
log("Cycle - Control by order (True = Cycle first):", R["by_order"], "| difference p = %.2g" % mo.pvalues.iloc[1])

R["decision"] = "POOL" if (R["tokens"]["p_signflip"] > .05 and R["tokens"]["tost_wide"] < .05) else "KEEP SEPARATE"
log("\nDECISION for the next steps:", R["decision"])
save_json(R, "02_h2.json")
log.save()
