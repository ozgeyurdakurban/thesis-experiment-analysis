"""
24_session_level_inference.py -- STEP 24 (new): inference when the SESSION is the unit of independence.

WHY: all main tests treat the 74 GROUPS as independent units. Participants of
the same laboratory session, however, shared the same room, instructions and
experimenter, and session-level shocks could make groups of one session
similar. The most conservative view treats each of the 13 sessions as a single
independent observation. With so few clusters ordinary clustered standard
errors are unreliable, so two methods designed for few clusters are used:

  * WILD CLUSTER BOOTSTRAP with Webb's six-point weights at the session level
    (Webb 2023; MacKinnon and Webb 2018), for the main regressions;
  * EXACT SESSION-LEVEL RANDOMIZATION (sign-flip) tests: each session's average
    difference keeps or flips its sign; with 13 sessions all 2^13 = 8,192
    sign patterns can be enumerated, so the p-value is exact.

Contrasts such as leaf - centre are turned into single coefficients by
re-coding the position dummies (explained next to each regression).
OUTPUT  outputs/logs/24_session_level_inference.txt, outputs/results/24_session_level.json
"""
import sys
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.common import load, Log, save_json, wild_boot_p, group_table, LOG2

warnings.filterwarnings("ignore")
D, Q = load()
D = D[D["adv_dec"] == 0].copy()   # analysis rule: only decisions entered by participants are analysed (69 recorded defaults are not choices)
log = Log("24_session_level_inference.txt")
R = {"wild_session": {}, "exact_session": {}}
D = D.copy()
D["star"] = D["leaf"] + D["centre"]
D["cyc_plus_half_leaf"] = D["cyc"] + 0.5 * D["leaf"]        # makes the 'leaf' coefficient = leaf - regular
D["cyc_plus_half_centre"] = D["cyc"] + 0.5 * D["centre"]    # makes the 'centre' coefficient = centre - regular
base = " + C(block_index) + block_round + partner_adv + C(pid)"
specs = {
    # with 'star' and 'leaf' as regressors, the coefficient on 'leaf' is (leaf effect - centre effect)
    "H3 leaf - centre": ("contribution ~ leaf + star + cyc" + base, "leaf", D),
    "H4 leaf - regular": ("contribution ~ leaf + centre + cyc_plus_half_leaf" + base, "leaf", D),
    "centre - regular": ("contribution ~ centre + leaf + cyc_plus_half_centre" + base, "centre", D),
    "H2 Cycle - Control": ("contribution ~ cyc + leaf + centre" + base, "cyc", D),
}
Qz = Q[["pid", "z_comp3"]]
DH1 = D.merge(Qz, on="pid", how="left").dropna(subset=["z_comp3"])
specs["H1 composite (+1 s.d.)"] = ("contribution ~ z_comp3 + leaf + centre + cyc + partner_adv + C(block_index) + block_round + C(session_code)",
                                   "z_comp3", DH1)
X6 = D[(D["round_number"] > 1) & (D["adv_dec"] == 0) & (D["lag_same_block"] == 1)]
specs["H6 slope (person FE)"] = ("contribution ~ lag_nbr_mean + leaf + centre + cyc + C(block_index) + block_round + C(pid)", "lag_nbr_mean", X6)

for name, (formula, coef, data) in specs.items():
    m_g = smf.ols(formula, data).fit(cov_type="cluster", cov_kwds={"groups": data["gid"]})
    m_s = smf.ols(formula, data).fit(cov_type="cluster", cov_kwds={"groups": data["session_code"]})
    p_webb, t0 = wild_boot_p(formula, data, coef, group="session_code", B=1999, seed=24, weights="webb")
    R["wild_session"][name] = dict(coef=m_g.params[coef], se_group=m_g.bse[coef], p_group=m_g.pvalues[coef],
                                   se_session=m_s.bse[coef], p_session_CR1=m_s.pvalues[coef], p_wild_webb_session=p_webb)
    log("%-24s %+.3f | groups: s.e. %.3f, p %.4f | sessions: s.e. %.3f, CR1 p %.4f, wild (Webb) p %.4f"
        % (name, m_g.params[coef], m_g.bse[coef], m_g.pvalues[coef], m_s.bse[coef], m_s.pvalues[coef], p_webb))

# --- Exact session-level sign-flip tests on group-level differences ---------------------------
GC = group_table(D, "contribution")
GC["session"] = [g.split("_")[0] for g in GC.index]
A = pd.read_pickle(config.DERIVED / "participant_log_odds.pkl")
A["session"] = A["gid"].str.split("_").str[0]
G_lo = A.groupby("gid")[["d1", "d2"]].mean()
G_lo["session"] = [g.split("_")[0] for g in G_lo.index]
patterns = np.array(list(product([1.0, -1.0], repeat=GC["session"].nunique())))     # all 8,192 sign patterns

def exact_test(values_by_session, side):
    m = values_by_session.mean()
    dist = (patterns * values_by_session.values).mean(1)
    if side == "less":
        return float(m), float((dist <= m + 1e-12).mean())
    if side == "greater":
        return float(m), float((dist >= m - 1e-12).mean())
    return float(m), float((np.abs(dist) >= abs(m) - 1e-12).mean())

tests = {"H3 leaf - centre (tokens)": ((GC["periphery"] - GC["center"]).groupby(GC["session"]).mean(), "less"),
         "H4 leaf - regular (tokens)": ((GC["periphery"] - GC["regular"]).groupby(GC["session"]).mean(), "less"),
         "centre - regular (tokens)": ((GC["center"] - GC["regular"]).groupby(GC["session"]).mean(), "two"),
         "H2 Cycle - Control (tokens)": ((GC["cycle"] - GC["control"]).groupby(GC["session"]).mean(), "two"),
         "H7 D1 > 0": (G_lo["d1"].groupby(G_lo["session"]).mean(), "greater"),
         "H7 D2 + log 2 (corner test)": ((G_lo["d2"] + LOG2).groupby(G_lo["session"]).mean(), "two"),
         "H7 D2 < 0 (sigma < 1)": (G_lo["d2"].groupby(G_lo["session"]).mean(), "less")}
for name, (v, side) in tests.items():
    m, p = exact_test(v, side)
    R["exact_session"][name] = dict(mean_of_session_means=m, p_exact=p, side=side, positive_sessions=int((v > 0).sum()), sessions=int(len(v)))
    log("Exact session sign-flip %-30s mean %+.3f, %s p = %.4f (%d of %d sessions positive)" % (name, m, side, p, (v > 0).sum(), len(v)))
save_json(R, "24_session_level.json")
log.save()
