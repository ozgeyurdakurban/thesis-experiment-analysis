"""
07_h1_prosocial_intensity.py -- STEP 7: hypothesis H1 (contributions rise with prosocial intensity).

MEASURES OF INTENSITY
  * dictator share: the share of a separate 100 TRY donated to the LOSEV charity
    (incentivized; in the act-based model its odds equal the intensity eta)
  * questionnaire composite: average of the standardized Likert scale, the two GPS
    altruism items and the SVO choices
  * revealed intensity: the log odds of the person's own giving share in the game

H1 has two parts: own intensity raises own giving; and the intensity of the
people one is linked to raises one's giving (through strategic complementarity).

EXTRA: a test that the SAME intensity governs the donation and the game
("invariance of preferences across environments", Stigler and Becker 1977):
the game's log odds should move one-for-one with the donation's log odds.

OUTPUT  outputs/logs/07_h1_prosocial_intensity.txt, outputs/results/07_h1.json
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json, wild_boot_p, LOG2

warnings.filterwarnings("ignore")
D, Q = load()
Dall = D.copy()                     # every seat, to locate neighbours
D = D[D["adv_dec"] == 0].copy()   # analysis rule: only decisions entered by participants are analysed (69 recorded defaults are not choices)
log = Log("07_h1_prosocial_intensity.txt")
R = {}
Qz = Q.copy()
Qz["z_dict"] = (Qz["dict_share"] - Qz["dict_share"].mean()) / Qz["dict_share"].std()
Qz["z_dictlo"] = (Qz["dict_lo"] - Qz["dict_lo"].mean()) / Qz["dict_lo"].std()
DD = D.merge(Qz[["pid", "z_dict", "z_dictlo", "z_comp3", "z_comp4", "dict_full"]], on="pid", how="left")
formula = "contribution ~ {v} + leaf + centre + cyc + partner_adv + C(block_index) + block_round + C(session_code)"

# --- Own intensity -------------------------------------------------------------
R["own"] = {}
for v in ["z_dict", "z_dictlo", "dict_full", "z_comp3", "z_comp4"]:
    d = DD.dropna(subset=[v])
    m = smf.ols(formula.format(v=v), d).fit(cov_type="cluster", cov_kwds={"groups": d["gid"]})
    p_wild, _ = wild_boot_p(formula.format(v=v), d, v)
    first = d[(d["round_number"] == 1) & (d["adv_dec"] == 0)]        # first round: before any feedback
    m1 = smf.ols("contribution ~ " + v + " + leaf + centre + cyc + C(session_code)", first).fit(cov_type="cluster", cov_kwds={"groups": first["gid"]})
    R["own"][v] = dict(coef=m.params[v], se=m.bse[v], p=m.pvalues[v], p_one_sided=m.pvalues[v] / 2 if m.params[v] > 0 else 1 - m.pvalues[v] / 2,
                       p_wild=p_wild, round1=m1.params[v], round1_p=m1.pvalues[v], n=int(d["pid"].nunique()))
    log("Own %-9s: %+.3f (s.e. %.3f, p %.4f; wild p %.4f) | first round %+.3f (p %.4f)"
        % (v, m.params[v], m.bse[v], m.pvalues[v], p_wild, m1.params[v], m1.pvalues[v]))
d = DD.dropna(subset=["z_dict", "z_comp3"])
m = smf.ols(formula.format(v="z_dict + z_comp3"), d).fit(cov_type="cluster", cov_kwds={"groups": d["gid"]})
R["together"] = dict(dict=m.params["z_dict"], dict_p=m.pvalues["z_dict"], comp=m.params["z_comp3"], comp_p=m.pvalues["z_comp3"])
log("Entered together: dictator %+.3f (p %.3f), composite %+.3f (p %.4f)" % (m.params["z_dict"], m.pvalues["z_dict"], m.params["z_comp3"], m.pvalues["z_comp3"]))

# --- Stability of revealed intensity across positions ----------------------------
R["stability"] = {}
for a, b in [("lo_control", "lo_cycle"), ("lo_control", "lo_center"), ("lo_control", "lo_periphery")]:
    x = Q[[a, b]].dropna()
    R["stability"][f"{a}~{b}"] = float(stats.spearmanr(x[a], x[b])[0])
log("Rank correlation of revealed intensity across positions:", {k: round(v, 3) for k, v in R["stability"].items()})

# --- Invariance between the donation and the game --------------------------------
inner = Q[(Q["svy_invalid"] == 0) & (Q["charity_d1"] > 0) & (Q["charity_d1"] < 100)].dropna(subset=["lo_regular"]).copy()
inner["dict_logodds"] = np.log(inner["charity_d1"] / (100 - inner["charity_d1"]))
mi = smf.ols("lo_regular ~ dict_logodds", inner).fit(cov_type="cluster", cov_kwds={"groups": inner["gid"]})
level = (Q["lo_regular"] - Q["dict_lo"]).dropna()
valid = Q[Q["svy_invalid"] == 0].dropna(subset=["lo_regular", "dict_share"])
R["invariance"] = dict(slope=mi.params["dict_logodds"], se=mi.bse["dict_logodds"], p_slope_equals_1=float(mi.t_test("dict_logodds = 1").pvalue),
                       n=len(inner), sigma_implied_by_levels=float(1 + level.mean() / LOG2), share_game=float(Q["sh_regular"].mean()),
                       share_dictator=float(valid["dict_share"].mean()), dictator_higher=float((valid["dict_share"] > valid["sh_regular"]).mean()),
                       wilcoxon_p=float(stats.wilcoxon(valid["dict_share"] - valid["sh_regular"]).pvalue))
log("Invariance: slope %.3f (s.e. %.3f), slope = 1 p %.2g (n = %d); levels imply sigma = %.2f; donation share %.3f vs game share %.3f"
    % (R["invariance"]["slope"], R["invariance"]["se"], R["invariance"]["p_slope_equals_1"], len(inner),
       R["invariance"]["sigma_implied_by_levels"], R["invariance"]["share_dictator"], R["invariance"]["share_game"]))

# --- Network part: intensity of linked partners ------------------------------------
pid_of = Dall.drop_duplicates("pid").set_index(["gid", "id_in_group"])["pid"]
QQ = Qz.set_index("pid")
def linked(row):
    if pd.isna(row["neighbor1_id"]):
        return [k for k in (1, 2, 3) if k != row["id_in_group"]]
    return [int(k) for k in (row["neighbor1_id"], row["neighbor2_id"]) if not pd.isna(k)]
def not_linked(row):
    return [k for k in (1, 2, 3) if k != row["id_in_group"] and k not in linked(row)]
X = DD[(DD["adv_dec"] == 0)].copy()
R["cross_effect"] = {}
for col in ["z_dict", "z_comp3"]:
    X["nb_" + col] = X.apply(lambda r: np.nanmean([QQ.loc[pid_of[(r["gid"], k)], col] for k in linked(r)]), axis=1)
    X["nn_" + col] = X.apply(lambda r: np.nanmean([QQ.loc[pid_of[(r["gid"], k)], col] for k in not_linked(r)]) if not_linked(r) else np.nan, axis=1)
    a = X[X["treatment"] != "star"].dropna(subset=[col, "nb_" + col])
    m = smf.ols(f"contribution ~ {col} + nb_{col} + cyc + C(block_index) + block_round + C(session_code)", a).fit(cov_type="cluster", cov_kwds={"groups": a["gid"]})
    b = X[X["pos"] == "periphery"].dropna(subset=[col, "nb_" + col, "nn_" + col])
    mb = smf.ols(f"contribution ~ {col} + nb_{col} + nn_{col} + C(block_index) + block_round + C(session_code)", b).fit(cov_type="cluster", cov_kwds={"groups": b["gid"]})
    R["cross_effect"][col] = dict(regular_neighbours=m.params["nb_" + col], se=m.bse["nb_" + col], leaf_linked=mb.params["nb_" + col],
                                  leaf_not_linked=mb.params["nn_" + col], p_difference=float(mb.t_test(f"nb_{col} = nn_{col}").pvalue))
    log("Cross effect (%s): neighbours in Control/Cycle %+.3f (s.e. %.3f); leaf: linked %+.3f vs not linked %+.3f (p %.3f)"
        % (col, m.params["nb_" + col], m.bse["nb_" + col], mb.params["nb_" + col], mb.params["nn_" + col], R["cross_effect"][col]["p_difference"]))
save_json(R, "07_h1.json")
log.save()
