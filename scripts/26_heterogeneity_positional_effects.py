"""
26_heterogeneity_positional_effects.py -- STEP 26 (new, exploratory): do positional effects differ across people?

The main tests pool all participants. Here the positional contrasts (H3: leaf -
centre, H4: leaf - regular, centre - regular) and the log-odds moments of H7
(D1, D2) are estimated separately for subgroups:
  * gender (women / men)
  * field of study (STEM, humanities and social sciences, mixed/undeclared)
  * year of study (years 1-2 / years 3-4)
  * questionnaire composite (below / above the median)
  * risk attitude (below / above the median)
For tokens, a participant fixed-effects regression with interactions is used
(position x subgroup), with group-clustered standard errors; the interaction
p-value tests whether the contrast differs between the two subgroups. For D1 and
D2 the participant-level log odds of step 4 are compared between subgroups.

All of this is EXPLORATORY: none of these splits was pre-specified, so the
p-values of the interaction tests are also Holm-adjusted within the family.
OUTPUT  outputs/logs/26_heterogeneity.txt, outputs/results/26_heterogeneity.json
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.common import load, Log, save_json, holm, LOG2

warnings.filterwarnings("ignore")
D, Q = load()
D = D[D["adv_dec"] == 0].copy()   # analysis rule: only decisions entered by participants are analysed (69 recorded defaults are not choices)
log = Log("26_heterogeneity.txt")
R = {}
Qh = Q[["pid", "female", "stem", "hass", "year_of_study", "z_comp3", "risk"]].copy()
Qh["senior"] = Qh["year_of_study"].isin(["3. sınıf", "4. sınıf"]).astype(float)
Qh.loc[Qh["year_of_study"].isna(), "senior"] = np.nan
Qh["high_comp"] = (Qh["z_comp3"] > Qh["z_comp3"].median()).astype(float).where(Qh["z_comp3"].notna())
Qh["high_risk"] = (Qh["risk"] > Qh["risk"].median()).astype(float).where(Qh["risk"].notna())
Qh["mixed_field"] = ((Qh["stem"] == 0) & (Qh["hass"] == 0)).astype(float)
splits = {"female": "women (1) vs men (0)", "stem": "STEM (1) vs other (0)", "hass": "humanities/social (1) vs other (0)",
          "senior": "years 3-4 (1) vs 1-2 (0)", "high_comp": "composite above median (1) vs below (0)",
          "high_risk": "risk above median (1) vs below (0)"}
DD = D.merge(Qh, on="pid", how="left")
DD["star"] = DD["leaf"] + DD["centre"]
interaction_p = {}
for var, label in splits.items():
    d = DD.dropna(subset=[var]).copy()
    d["h"] = d[var]
    # Re-coded dummies so that coefficients are the contrasts directly:
    #   'leaf' with 'star' present            -> leaf - centre
    #   'leaf' with 'cyc + 0.5*leaf'          -> leaf - regular
    out = {}
    for name, rhs, coef in [("leaf_minus_centre", "leaf + star + cyc", "leaf"),
                            ("leaf_minus_regular", "leaf + centre + cyc_hl", "leaf"),
                            ("centre_minus_regular", "centre + leaf + cyc_hc", "centre")]:
        d["cyc_hl"], d["cyc_hc"] = d["cyc"] + 0.5 * d["leaf"], d["cyc"] + 0.5 * d["centre"]
        terms = rhs.split(" + ")
        f = "contribution ~ " + " + ".join(terms + [f"{t}:h" for t in terms]) + " + C(block_index) + block_round + partner_adv + C(pid)"
        m = smf.ols(f, d).fit(cov_type="cluster", cov_kwds={"groups": d["gid"]})
        b0, bi = m.params[coef], m.params[f"{coef}:h"]
        V = m.cov_params()
        se1 = float(np.sqrt(V.loc[coef, coef] + V.loc[f"{coef}:h", f"{coef}:h"] + 2 * V.loc[coef, f"{coef}:h"]))
        out[name] = dict(group0=float(b0), se0=float(m.bse[coef]), group1=float(b0 + bi), se1=se1,
                         difference=float(bi), p_difference=float(m.pvalues[f"{coef}:h"]))
        interaction_p[f"{var}:{name}"] = float(m.pvalues[f"{coef}:h"])
    # Log-odds moments by subgroup (participant level, averaged within groups of the subgroup)
    A = pd.read_pickle(config.DERIVED / "participant_log_odds.pkl").merge(Qh[["pid", var]], on="pid").dropna(subset=[var])
    lo = {}
    for val in (0.0, 1.0):
        a = A[A[var] == val]
        lo[int(val)] = dict(D1=float(a["d1"].mean()), D2=float(a["d2"].mean()), sigma=float(1 + a["d2"].mean() / LOG2), n=int(len(a)))
    md = smf.ols(f"d2 ~ {var}", A).fit(cov_type="cluster", cov_kwds={"groups": A["gid"]})
    m1 = smf.ols(f"d1 ~ {var}", A).fit(cov_type="cluster", cov_kwds={"groups": A["gid"]})
    lo["p_D2_difference"], lo["p_D1_difference"] = float(md.pvalues[var]), float(m1.pvalues[var])
    interaction_p[f"{var}:D2"], interaction_p[f"{var}:D1"] = lo["p_D2_difference"], lo["p_D1_difference"]
    R[var] = dict(label=label, tokens=out, log_odds=lo, n1=int(Qh[var].eq(1).sum()), n0=int(Qh[var].eq(0).sum()))
    log("[%s] %s (n = %d / %d)" % (var, label, R[var]["n1"], R[var]["n0"]))
    for name, v in out.items():
        log("   %-22s group 0: %+.3f (s.e. %.3f) | group 1: %+.3f (s.e. %.3f) | difference p %.3f"
            % (name, v["group0"], v["se0"], v["group1"], v["se1"], v["p_difference"]))
    log("   log odds: D1 %.3f vs %.3f (p %.3f); D2 %.3f vs %.3f (p %.3f) -> sigma(lambda = 0) %.2f vs %.2f"
        % (lo[0]["D1"], lo[1]["D1"], lo["p_D1_difference"], lo[0]["D2"], lo[1]["D2"], lo["p_D2_difference"], lo[0]["sigma"], lo[1]["sigma"]))
keys = list(interaction_p)
adj = holm([interaction_p[k] for k in keys])
R["holm"] = {k: dict(raw=interaction_p[k], holm=float(a)) for k, a in zip(keys, adj)}
smallest = sorted(R["holm"].items(), key=lambda kv: kv[1]["raw"])[:5]
log("Smallest interaction p-values (raw -> Holm over %d tests):" % len(keys),
    {k: "%.3f -> %.3f" % (v["raw"], v["holm"]) for k, v in smallest})
save_json(R, "26_heterogeneity.json")
log.save()
