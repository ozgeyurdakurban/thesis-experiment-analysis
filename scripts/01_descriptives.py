"""
01_descriptives.py -- STEP 1: describe the data before testing anything.

WHY: the answers decide which tools the later steps need.
  * Are most contributions interior (between 0 and 15)? The model predicts interior
    choices; if many choices sit at 0 or 15 we need a "censored" likelihood.
  * Do sessions differ? If so, regressions must control for the session.
  * Was the random assignment of network orders balanced?

OUTPUT  outputs/logs/01_descriptives.txt, outputs/results/01_descriptives.json
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json, group_table

warnings.filterwarnings("ignore")
D, Q = load()
R0 = D[D["adv_dec"] == 0]                 # decisions the participants actually entered
log = Log("01_descriptives.txt")
R = {}

# --- 1.1 Who took part? ---------------------------------------------------------
QV = Q[Q["svy_invalid"] == 0]             # participants with a valid questionnaire
log("=== 1.1 Sample")
log("Valid questionnaires:", len(QV), "| women", int((QV["gender"] == "Kadın").sum()), "| men", int((QV["gender"] == "Erkek").sum()),
    "| not reported", int((QV["gender"] == "Belirtmek istemiyorum").sum()))
log("Age:", QV["age"].value_counts().to_dict())
log("Field:", QV["field_of_study"].value_counts().to_dict())
R["n"] = dict(participants=int(len(Q)), groups=int(Q["gid"].nunique()), decisions=int(len(D)), sessions=int(D["session_code"].nunique()),
              valid_questionnaires=int(len(QV)), decisions_entered=int(len(R0)), participants_entered=int(R0["pid"].nunique()))

# --- 1.2 How are contributions distributed? ------------------------------------
c = R0["contribution"]
R["distribution"] = dict(mean_all=float(D["contribution"].mean()), sd_all=float(D["contribution"].std()), mean_entered=float(c.mean()),
                         zero=float((c == 0).mean()), full=float((c == 15).mean()), interior=float(((c > 0) & (c < 15)).mean()),
                         multiple_of_5=float((c % 5 == 0).mean()), median=float(c.median()))
log("\n=== 1.2 Distribution of contributions (entered decisions)"); log(R["distribution"])

# --- 1.3 Contributions and giving shares by position ----------------------------
rows = []
for p in ["control", "cycle", "center", "periphery"]:
    a, b = R0[R0["pos"] == p], R0[R0["pos"] == p]
    rows.append(dict(position=p, n=len(a), mean=a["contribution"].mean(), sd=a["contribution"].std(),
                     zero=(b["contribution"] == 0).mean(), full=(b["contribution"] == 15).mean(), giving_share=b["share"].mean()))
T = pd.DataFrame(rows)
log("\n=== 1.3 By position"); log(T.round(3).to_string())
R["by_position"] = T.set_index("position").to_dict("index")
GC, GS = group_table(R0, "contribution"), group_table(R0, "share")     # group-level averages
cols = ["control", "cycle", "regular", "center", "periphery"]
R["group_means_tokens"] = GC[cols].mean().to_dict()
R["group_means_share"] = GS[cols].mean().to_dict()
log("Group-level means, tokens:", GC[cols].mean().round(3).to_dict())
log("Group-level means, giving share:", GS[cols].mean().round(4).to_dict())

# --- 1.4 How do contributions evolve over the game? ----------------------------
zero_by_round = R0.groupby("round_number")["contribution"].apply(lambda s: (s == 0).mean())
R["dynamics"] = dict(first3=float(R0[R0["round_number"] <= 3]["contribution"].mean()), last3=float(R0[R0["round_number"] >= 16]["contribution"].mean()),
                     zero_round1=float(zero_by_round.iloc[0]), zero_round18=float(zero_by_round.iloc[-1]),
                     by_block=R0.groupby("block_index")["contribution"].mean().to_dict(),
                     by_round_in_block=R0.groupby("block_round")["contribution"].mean().to_dict())
log("\n=== 1.4 Dynamics"); log(R["dynamics"])

# --- 1.5 Do sessions differ? Variance decomposition ----------------------------
session_means = R0.groupby("session_code")["contribution"].mean()
group_means = R0.groupby(["session_code", "gid"])["contribution"].mean().reset_index()
kw = stats.kruskal(*[x["contribution"].values for _, x in group_means.groupby("session_code")])
# Mixed model: contribution = overall mean + session effect + group effect + person effect + noise
mm = smf.mixedlm("contribution ~ 1", R0, groups=R0["session_code"], re_formula="1",
                 vc_formula={"g": "0 + C(gid)", "p": "0 + C(pid)"}).fit(reml=True)
v_sess, (v_grp, v_part), v_res = mm.cov_re.iloc[0, 0], mm.vcomp, mm.scale
tot = v_sess + v_grp + v_part + v_res
R["sessions"] = dict(min=float(session_means.min()), max=float(session_means.max()), kruskal_p=float(kw.pvalue),
                     share_session=float(v_sess / tot), share_group=float(v_grp / tot), share_participant=float(v_part / tot), share_within=float(v_res / tot),
                     means=session_means.to_dict())
log("\n=== 1.5 Sessions"); log(R["sessions"])

# --- 1.6 Was the random assignment balanced? -----------------------------------
G = Q.groupby("gid").agg(seq=("block_order", "first"), so=("star_order", "first"), comp3=("comp3", "mean"),
                         dict=("dict_share", "mean"), fem=("female", "mean"))
R["balance"] = dict(sequence_counts=G["seq"].value_counts().to_dict(), sequence_p=float(stats.chisquare(G["seq"].value_counts().values).pvalue),
                    star_order_counts=G["so"].value_counts().sort_index().to_dict(), star_order_p=float(stats.chisquare(G["so"].value_counts().values).pvalue))
for v in ["comp3", "dict", "fem"]:
    x = G.dropna(subset=[v])
    R["balance"][f"kruskal_sequence_{v}"] = float(stats.kruskal(*[a[v].values for _, a in x.groupby("seq")]).pvalue)
    R["balance"][f"kruskal_star_order_{v}"] = float(stats.kruskal(*[a[v].values for _, a in x.groupby("so")]).pvalue)
log("\n=== 1.6 Balance of the randomization"); log(R["balance"])

# --- 1.7 Questionnaires and the charity donation --------------------------------
R["questionnaire"] = dict(donation_mean=float(QV["charity_d1"].mean()), donation_median=float(QV["charity_d1"].median()),
                          donate_all=float((QV["charity_d1"] == 100).mean()), donate_nothing=float((QV["charity_d1"] == 0).mean()),
                          svo_all_three_prosocial=float((QV["svo"] == 3).mean()))
log("\n=== 1.7 Questionnaires"); log(R["questionnaire"])
save_json(R, "01_descriptives.json")
log.save()
