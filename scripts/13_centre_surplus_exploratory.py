"""
13_centre_surplus_exploratory.py -- STEP 13 (EXPLORATORY): where does the centre's surplus come from?

THE PUZZLE: the centre gives MORE than a leaf (this is why H3 is rejected) and
her giving share is higher than a regular member's (D1 > 0, which is why H7's
centre moment fails). No point of the CES family with sigma < 1 can produce
D1 > 0, so the surplus is something the model does not contain.

A CANDIDATE: VISIBILITY. After each round a player learns the pool total of her
closed neighbourhood. A leaf's neighbourhood is {herself, centre}, so a leaf can
work out the centre's individual contribution exactly. Nobody else's individual
contribution is revealed: in Control and Cycle every player sees the total of
all three, and the leaves' contributions stay hidden. So only the centre is
"watched". Two implications are tested:
  (1) EXPERIENCE: does the centre's surplus depend on when the Star is met?
  (2) WITHIN-BLOCK DYNAMICS: does the surplus grow or shrink over the 6 rounds?
  (3) NORM TRANSMISSION: a person who, as a leaf, watched a generous centre, should
      give more when she becomes the centre herself. PLACEBO: what the OTHER leaf
      gave (which she could not see) should not matter.
  (4) Is the surplus related to intensity or gender? (A mechanical negative
      relation with revealed intensity is expected from regression to the mean.)

OUTPUT  outputs/logs/13_centre_surplus.txt, outputs/results/13_centre_surplus.json
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json

warnings.filterwarnings("ignore")
D, Q = load()
log = Log("13_centre_surplus.txt")
R = {}
Sall = D[D["treatment"] == "star"]                          # what participants observed, as recorded
R0 = D[D["adv_dec"] == 0].copy()
R0 = R0.merge(Q[["pid", "c_regular", "lo_regular"]], on="pid")
R0["dev_reg"] = R0["contribution"] - R0["c_regular"]        # deviation from one's own regular-block average
St = R0[R0["treatment"] == "star"].copy()

# (1) Deviation from own regular average, by the block in which the Star was met
tab = St.groupby(["star_order", "pos"])["dev_reg"].mean().unstack()
R["dev_by_order"] = tab.to_dict("index")
log("(1) Deviation from own regular average, by Star order:")
log(tab.round(3).to_string())

# (2) Within-block slope of the centre relative to the leaf
m2 = smf.ols("contribution ~ centre*block_round + C(block_index) + C(pid)", St).fit(cov_type="cluster", cov_kwds={"groups": St["gid"]})
R["within_block"] = dict(centre_x_round=m2.params["centre:block_round"], se=m2.bse["centre:block_round"], p=m2.pvalues["centre:block_round"])
log("(2) Inside the Star block: centre x round %+.3f (s.e. %.3f, p %.3f)" % (m2.params["centre:block_round"], m2.bse["centre:block_round"], m2.pvalues["centre:block_round"]))

# (3) Norm transmission: for every round in which a person is the centre, average what
#     she SAW the centre give in her earlier rounds as a leaf (same block).
St = St.sort_values(["pid", "round_number"])
centre_by_round = Sall[Sall["pos"] == "center"].set_index(["gid", "round_number"])["contribution"]
leaf_rows = Sall[Sall["pos"] == "periphery"][["gid", "round_number", "pid", "contribution"]]
St["centre_now"] = [centre_by_round.get((g, r), np.nan) for g, r in zip(St["gid"], St["round_number"])]
obs = []
for pid, a in St.groupby("pid"):
    seen, unseen = [], []          # observed centre contributions; unobserved other-leaf contributions
    for _, r in a.iterrows():
        if r["pos"] == "center":
            obs.append(dict(pid=pid, gid=r["gid"], round_number=r["round_number"], c=r["contribution"],
                            seen=np.mean(seen) if seen else np.nan, unseen=np.mean(unseen) if unseen else np.nan,
                            c_regular=r["c_regular"], block_index=r["block_index"], block_round=r["block_round"]))
        else:
            seen.append(r["centre_now"])
            other = leaf_rows[(leaf_rows["gid"] == r["gid"]) & (leaf_rows["round_number"] == r["round_number"]) & (leaf_rows["pid"] != pid)]["contribution"]
            if len(other):
                unseen.append(other.iloc[0])
O = pd.DataFrame(obs).dropna(subset=["seen"])
m3 = smf.ols("c ~ seen + c_regular + C(block_index) + block_round", O).fit(cov_type="cluster", cov_kwds={"groups": O["gid"]})
R["norm"] = dict(coef=m3.params["seen"], se=m3.bse["seen"], p=m3.pvalues["seen"], n=len(O))
log("(3) Centre contribution watched as a leaf -> own contribution as centre (own regular average held fixed): %+.3f (s.e. %.3f, p %.4f), n = %d"
    % (m3.params["seen"], m3.bse["seen"], m3.pvalues["seen"], len(O)))
O2 = O.dropna(subset=["unseen"])
m4 = smf.ols("c ~ seen + unseen + c_regular + C(block_index) + block_round", O2).fit(cov_type="cluster", cov_kwds={"groups": O2["gid"]})
R["norm_placebo"] = dict(seen=m4.params["seen"], seen_se=m4.bse["seen"], unseen=m4.params["unseen"], unseen_se=m4.bse["unseen"],
                         p_diff=float(m4.t_test("seen = unseen").pvalue), n=len(O2))
log("(3) Placebo: watched centre %+.3f (s.e. %.3f) vs unwatched other leaf %+.3f (s.e. %.3f); difference p = %.3f, n = %d"
    % (m4.params["seen"], m4.bse["seen"], m4.params["unseen"], m4.bse["unseen"], R["norm_placebo"]["p_diff"], len(O2)))

# (4) Person-level D1 by intensity tercile and by gender
Qd = Q[["pid", "gid", "lo_center", "lo_regular", "comp3", "female"]].dropna(subset=["lo_center", "lo_regular"]).copy()
Qd["d1"] = Qd["lo_center"] - Qd["lo_regular"]
Qd["tercile"] = pd.qcut(Qd["lo_regular"], 3, labels=["low", "middle", "high"])
R["d1_by_revealed_tercile"] = Qd.groupby("tercile", observed=True)["d1"].mean().to_dict()
log("(4) Person-level D1 by tercile of revealed intensity:", {k: round(v, 3) for k, v in R["d1_by_revealed_tercile"].items()},
    "(a negative slope is expected mechanically, from regression to the mean)")
Qc = Qd.dropna(subset=["comp3"]).copy()
Qc["tc"] = pd.qcut(Qc["comp3"], 3, labels=["low", "middle", "high"])
R["d1_by_comp3_tercile"] = Qc.groupby("tc", observed=True)["d1"].mean().to_dict()
log("(4) D1 by tercile of the questionnaire composite:", {k: round(v, 3) for k, v in R["d1_by_comp3_tercile"].items()})
Qg = Qd.dropna(subset=["female"])
mg = smf.ols("d1 ~ female", Qg).fit(cov_type="cluster", cov_kwds={"groups": Qg["gid"]})
R["d1_female"] = dict(coef=mg.params["female"], p=mg.pvalues["female"])
log("(4) D1 gender difference (women): %+.3f (p %.3f)" % (mg.params["female"], mg.pvalues["female"]))
save_json(R, "13_centre_surplus.json")
log.save()
