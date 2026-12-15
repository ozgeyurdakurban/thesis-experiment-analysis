"""
00_prepare_data.py -- build the two analysis tables from the raw oTree export.

WHAT THIS SCRIPT DOES
  1. Reads the decision-level data (one row = one participant in one round).
  2. Adds the quantities of the model of Chapter 2 to every row:
       - the position of the participant (regular member, star centre, star leaf),
       - the prices she faces (theta and Lambda),
       - her full income W (what she would earn by giving nothing),
       - her giving share pi = theta * contribution / W, and its log odds.
  3. Checks that the data are internally consistent (earnings formula, totals).
  4. Flags the decisions that the experimenter had to "advance" for a
     participant who did not respond (the software then records a zero).
  5. Builds a participant-level table with questionnaire measures and
     summaries of each person's behaviour.

SAMPLE RULE (agreed with the thesis supervisor): nobody is dropped. Advanced
decisions are marked with indicator variables instead.

INPUT   data/raw/experiment_data.xlsx, data/raw/pagetimes/*.csv
OUTPUT  data/derived/decisions.pkl, data/derived/participants.pkl (private)
        outputs/logs/00_prepare_data.txt (shared)
"""
import sys
from pathlib import Path

import warnings

import numpy as np
import pandas as pd

# log(0) occurs for zero contributions; those rows are set to missing on purpose,
# so the "divide by zero" warning is harmless and is silenced here.
warnings.filterwarnings("ignore", category=RuntimeWarning)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.common import Log, save_json

log = Log("00_prepare_data.txt")
e, beta = config.ENDOWMENT, config.BETA

# ---------------------------------------------------------------------------
# 1. Read the raw data (first sheet = the full sample, nobody excluded)
# ---------------------------------------------------------------------------
D = pd.read_excel(config.RAW_XLSX, sheet_name=0)
D["session_date"] = D["session_date"].astype(str).str[:10]
# Unique identifiers: a group is "session + group number", a person "session + oTree code"
D["gid"] = D["session_code"] + "_" + D["group_no"].astype(str)
D["pid"] = D["session_code"] + "_" + D["participant_code"]

# ---------------------------------------------------------------------------
# 2. Positions and prices
# ---------------------------------------------------------------------------
# In the Star network a player is either the centre ('center') or a leaf
# ('periphery'); in Control and Cycle everybody is a 'regular' member.
D["pos"] = np.where(D["treatment"] == "star", D["network_role"], D["treatment"]).astype(str)
D["pos3"] = D["pos"].replace({"control": "regular", "cycle": "regular"})
D["theta"] = D["pos"].map(config.THETA)              # private price of giving
D["Lam"] = D["pos"].map(config.LAMBDA_MULT)          # impact multiplier
D["mp"] = beta / D["neighborhood_size"]              # marginal per-capita return beta/d

# Neighbours' contributions S, full income W, material payoff X, giving share pi
D["S"] = D["neighborhood_total_contribution"] - D["contribution"]
D["W"] = e + D["mp"] * D["S"]
D["X"] = e - D["contribution"] + D["mp"] * D["neighborhood_total_contribution"]
D["share"] = D["theta"] * D["contribution"] / D["W"]

# ---------------------------------------------------------------------------
# 3. Consistency checks: these must all be zero / true
# ---------------------------------------------------------------------------
checks = {}
checks["max |model payoff - recorded payoff|"] = float((D["X"] - D["round_payoff_points"]).abs().max())
group_sum = D.groupby(["gid", "round_number"])["contribution"].transform("sum")
checks["rows where group total does not match"] = int((group_sum != D["group_total_contribution"]).sum())
centre = D[D["network_role"] == "center"].set_index(["gid", "round_number"])["contribution"].rename("c_centre")
D = D.join(centre, on=["gid", "round_number"])
wrong = (((D["pos"] != "periphery") & (D["neighborhood_total_contribution"] != group_sum))
         | ((D["pos"] == "periphery") & (D["neighborhood_total_contribution"] != D["contribution"] + D["c_centre"])))
checks["rows where neighbourhood total does not match"] = int(wrong.sum())
checks["rounds as centre per person (should all be 2)"] = D[D["pos"] == "center"].groupby("pid").size().value_counts().to_dict()
checks["theta equals 1 - beta/d"] = bool(np.allclose(D["theta"], 1 - D["mp"]))

# ---------------------------------------------------------------------------
# 4. Indicators for advanced (non-responding) decisions
# ---------------------------------------------------------------------------
D["adv_dec"] = D["contribution_advanced"].fillna(0).astype(int)            # this decision was advanced
D["adv_person"] = (D.groupby("pid")["adv_dec"].transform("sum") > 0).astype(int)
D["adv_grp"] = (D.groupby("gid")["adv_dec"].transform("sum") > 0).astype(int)
D["partner_adv"] = ((D.groupby(["gid", "round_number"])["adv_dec"].transform("sum") - D["adv_dec"]) > 0).astype(int)
D["set3"] = D["veri_seti_3"].astype(int)       # 1 = group without any advanced decision

# Simple 0/1 indicators that regressions use
D["leaf"] = (D["pos"] == "periphery") * 1
D["centre"] = (D["pos"] == "center") * 1
D["cyc"] = (D["pos"] == "cycle") * 1
D["star"] = (D["treatment"] == "star") * 1
# In which block (1st, 2nd or 3rd) did the group play the Star network?
star_order = D[D["treatment"] == "star"].groupby("gid")["block_index"].first().rename("star_order")
D = D.join(star_order, on="gid")
D["zero"] = (D["contribution"] == 0) * 1
D["full"] = (D["contribution"] == 15) * 1
# Log odds of the giving share (only defined for interior contributions)
interior = (D["contribution"] > 0) & (D["contribution"] < 15)
D["logodds"] = np.where(interior, np.log(D["share"] / (1 - D["share"])), np.nan)

# ---------------------------------------------------------------------------
# 5. Lagged variables (what a participant saw in the previous round)
# ---------------------------------------------------------------------------
# After each round a participant learns the total of her pool, so she knows
# the sum of her neighbours' contributions S. We keep the average per neighbour.
D = D.sort_values(["pid", "round_number"])
D["nbr_mean"] = D["S"] / (D["neighborhood_size"] - 1)
D["lag_nbr_mean"] = D.groupby("pid")["nbr_mean"].shift(1)
D["lag_own"] = D.groupby("pid")["contribution"].shift(1)
D["lag2_own"] = D.groupby("pid")["contribution"].shift(2)
D["lag2_nbr_mean"] = D.groupby("pid")["nbr_mean"].shift(2)
D["lag_same_block"] = (D.groupby("pid")["block_index"].shift(1) == D["block_index"]) * 1
D["lag2_same_block"] = (D.groupby("pid")["block_index"].shift(2) == D["block_index"]) * 1
D["lag_adv_any"] = D.groupby("pid")["partner_adv"].shift(1).fillna(0) + D.groupby("pid")["adv_dec"].shift(1).fillna(0)
D["own_lag_adv"] = D.groupby("pid")["adv_dec"].shift(1).fillna(0)          # own previous decision was not entered
D.loc[D["own_lag_adv"] == 1, "lag_own"] = np.nan                            # a recorded default is not a lagged choice
D.loc[D.groupby("pid")["adv_dec"].shift(2).fillna(0) == 1, "lag2_own"] = np.nan
# "Adaptive" full income: neighbours are expected to give what they gave last round
D["W_lag"] = e + D["mp"] * D["lag_nbr_mean"] * (D["neighborhood_size"] - 1)

# ---------------------------------------------------------------------------
# 6. Questionnaires: answers of the 4 participants whose decisions were advanced
#    are software defaults, not real answers -> set to missing
# ---------------------------------------------------------------------------
survey_cols = ([f"pt_b{i}" for i in range(1, 11)]
               + ["alt_c1", "alt_c2", "charity_d1", "svo_a1", "svo_a2", "svo_a3", "gender", "field_of_study",
                  "risk_attitude", "age", "year_of_study", "cgpa", "monthly_income"])
D["svy_invalid"] = (D["veri_kalite"] == "ilerletilmis_ardisik").astype(int)
for c in survey_cols:
    D[c] = D[c].astype(object)
    D.loc[D["svy_invalid"] == 1, c] = np.nan

# ---------------------------------------------------------------------------
# 7. Decision times from the oTree PageTimes files
# ---------------------------------------------------------------------------
pt = pd.concat([pd.read_csv(f) for f in sorted(config.PAGETIMES_DIR.glob("*.csv"))]).drop_duplicates()
pt = pt.sort_values(["participant_code", "epoch_time_completed"])
pt["dur"] = pt.groupby("participant_code")["epoch_time_completed"].diff()   # seconds on the page
ct = (pt[pt["page_name"] == "Contribution"][["session_code", "participant_code", "round_number", "dur"]]
      .drop_duplicates(["session_code", "participant_code", "round_number"]))
D = D.merge(ct, on=["session_code", "participant_code", "round_number"], how="left")
D["ldur"] = np.log(D["dur"].clip(lower=1))
D = D.sort_values(["session_code", "group_no", "id_in_group", "round_number"]).reset_index(drop=True)

# ---------------------------------------------------------------------------
# 8. Participant-level table
# ---------------------------------------------------------------------------
first = D.groupby("pid").first()
Q = first[["session_code", "session_date", "gid", "group_no", "id_in_group", "block_order", "star_order",
           "adv_person", "adv_grp", "set3", "svy_invalid", "consent_given"] + survey_cols].copy()
for c in [f"pt_b{i}" for i in range(1, 11)] + ["alt_c1", "alt_c2", "charity_d1"]:
    Q[c] = pd.to_numeric(Q[c], errors="coerce")
Q["likert"] = Q[[f"pt_b{i}" for i in range(1, 11)]].mean(axis=1)        # 10-item prosocial scale (1-7)
Q["anchor"] = (Q["alt_c1"] + Q["alt_c2"]) / 2                             # two GPS altruism items (0-10)
# SVO: number of the three choices that are equal-split (B) or other-favouring (C)
Q["svo"] = Q[["svo_a1", "svo_a2", "svo_a3"]].isin(["B", "C"]).sum(axis=1).where(Q["svo_a1"].notna())
Q["dict_share"] = Q["charity_d1"] / 100                                   # share of 100 TRY donated to LOSEV
Q["dict_full"] = (Q["charity_d1"] == 100).astype(float).where(Q["charity_d1"].notna())
Q["dict_lo"] = np.log((Q["charity_d1"] + 0.5) / (100 - Q["charity_d1"] + 0.5))   # log odds (0.5 TRY correction)
z = lambda s: (s - s.mean()) / s.std()                                    # standardize: mean 0, s.d. 1
for v in ["likert", "anchor", "svo", "dict_share"]:
    Q["z_" + v] = z(Q[v])
Q["comp3"] = Q[["z_likert", "z_anchor", "z_svo"]].mean(axis=1)            # questionnaire composite
Q["comp4"] = Q[["z_likert", "z_anchor", "z_svo", "z_dict_share"]].mean(axis=1)
Q["z_comp3"] = z(Q["comp3"])
Q["z_comp4"] = z(Q["comp4"])
Q["female"] = (Q["gender"] == "Kadın").astype(float).where(Q["gender"].notna() & (Q["gender"] != "Belirtmek istemiyorum"))
Q["stem"] = (Q["field_of_study"] == "Sayısal (STEM)").astype(float).where(Q["field_of_study"].notna())
Q["hass"] = (Q["field_of_study"] == "Sözel (HASS)").astype(float).where(Q["field_of_study"].notna())
RISK = {"Çok az risk alırım": 1, "Az risk alırım": 2, "Bazen risk alırım": 3, "Orta düzeyde risk alırım": 4,
        "Risk almayı severim": 5, "Sık sık risk alırım": 6, "Oldukça riskli kararlar alırım": 7, "Tam anlamıyla risk severim": 8}
Q["risk"] = Q["risk_attitude"].map(RISK)

# Behavioural summaries use only decisions the participant actually entered
R0 = D[D["adv_dec"] == 0]
for p in ["control", "cycle", "center", "periphery"]:
    Q["c_" + p] = R0[R0["pos"] == p].groupby("pid")["contribution"].mean()
    Q["sh_" + p] = R0[R0["pos"] == p].groupby("pid")["share"].mean()
Q["c_regular"] = R0[R0["pos3"] == "regular"].groupby("pid")["contribution"].mean()
Q["sh_regular"] = R0[R0["pos3"] == "regular"].groupby("pid")["share"].mean()
Q["c_mean"] = R0.groupby("pid")["contribution"].mean()
Q["c_r1"] = R0[R0["round_number"] == 1].set_index("pid")["contribution"]
Q["dur_mean"] = R0.groupby("pid")["ldur"].mean()

# "Revealed intensity": log odds of a person's aggregate giving share at each position
agg = R0.groupby(["pid", "pos3"]).agg(c=("contribution", "sum"), W=("W", "sum"), th=("theta", "first")).reset_index()
agg["sh"] = agg["th"] * agg["c"] / agg["W"]
agg["lo"] = np.where((agg["sh"] > 0) & (agg["sh"] < 1), np.log(agg["sh"] / (1 - agg["sh"])), np.nan)
LO = agg.pivot(index="pid", columns="pos3", values="lo")
Q["lo_regular"], Q["lo_center"], Q["lo_periphery"] = LO["regular"], LO["center"], LO["periphery"]
for block, name in [("control", "lo_control"), ("cycle", "lo_cycle")]:
    a = R0[R0["pos"] == block].groupby("pid").agg(c=("contribution", "sum"), W=("W", "sum"))
    s = 0.5 * a["c"] / a["W"]
    Q[name] = pd.Series(np.where((s > 0) & (s < 1), np.log(s / (1 - s)), np.nan), index=s.index)
# At the Leontief end (sigma = 0, lambda = 0) intensity equals giving / private consumption
reg = R0[R0["pos3"] == "regular"]
Q["eta_leontief"] = reg.groupby("pid")["contribution"].sum() / reg.groupby("pid")["X"].sum()
Q["never_gives"] = (R0.groupby("pid")["contribution"].max() == 0).astype(int)
Q = Q.reset_index()

D.to_pickle(config.DERIVED / "decisions.pkl")
Q.to_pickle(config.DERIVED / "participants.pkl")

# ---------------------------------------------------------------------------
# 9. Report
# ---------------------------------------------------------------------------
log("Consistency checks:", checks)
log("Participants", D["pid"].nunique(), "| groups", D["gid"].nunique(), "| decisions", len(D), "| sessions", D["session_code"].nunique())
log("Advanced decisions", int(D["adv_dec"].sum()), "| participants with an advanced decision", int(D[D["adv_person"] == 1]["pid"].nunique()),
    "| groups affected", int(D[D["adv_grp"] == 1]["gid"].nunique()), "| invalid questionnaires", int(Q["svy_invalid"].sum()))
log("Groups without any advanced decision (Set 3):", int(Q[Q["set3"] == 1]["gid"].nunique()), "groups,", int(Q["set3"].sum()), "participants")
log("Groups by position of the Star block:", Q.groupby("gid")["star_order"].first().value_counts().sort_index().to_dict())
log("Decisions with a decision time:", int(D["dur"].notna().sum()))
save_json(dict(checks={k: str(v) for k, v in checks.items()}, participants=int(D["pid"].nunique()), groups=int(D["gid"].nunique()),
               decisions=len(D)), "00_prepare_data.json")
log.save()
