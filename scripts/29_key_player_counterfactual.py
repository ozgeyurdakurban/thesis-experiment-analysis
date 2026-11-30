"""
29_key_player_counterfactual.py -- STEP 29 (new): who should sit at the centre of the star?

ECONOMIC QUESTION: in the star, a token given by the centre benefits both
leaves, while a token given by a leaf benefits only the centre. At the Leontief
corner (sigma = 0, lambda = 0) prices of giving have no substitution effect, so
the planner cannot raise efficiency by making giving cheaper at the centre.
But she can choose WHO sits there. By Chapter 2 (Proposition leontief_star (i))
the centre gives more than a leaf exactly when she is more prosocial.

For every group, the Leontief equilibrium of the star is computed for each of
the three possible choices of centre, using each member's revealed proportion
kappa_i = X_i / c_i from the regular blocks (private consumption per unit of
giving). Best responses (with the bounds 0 and 15) are iterated to the fixed point:
    centre: c_C = min(15, (e + (beta/3) * (c_L1 + c_L2)) / (theta_C + kappa_C))
    leaf:   c_L = min(15, (e + (beta/2) * c_C) / (theta_L + kappa_L))
We then compare normalized social efficiency when the MOST prosocial member
(lowest kappa) is the centre, when the LEAST prosocial member is the centre,
and on average over the three assignments, and in the complete network.

OUTPUT  outputs/logs/29_key_player_counterfactual.txt, outputs/results/29_key_player.json
"""
import sys
import warnings
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json, signflip

warnings.filterwarnings("ignore")
D, Q = load()
log = Log("29_key_player_counterfactual.txt")
R = {}
e, b = 15.0, 1.5

def nse_star(cC, cL1, cL2):
    X = (e - cC + 0.5 * (cC + cL1 + cL2)) + (e - cL1 + 0.75 * (cL1 + cC)) + (e - cL2 + 0.75 * (cL2 + cC))
    return (X - 45) / 22.5

def star_equilibrium(kC, kL1, kL2, iters=500):
    """Leontief best-response iteration on the star (kappa = inf means the person never gives)."""
    c = np.array([5.0, 5.0, 5.0])
    for _ in range(iters):
        cC = 0.0 if np.isinf(kC) else min(e, (e + (b / 3) * (c[1] + c[2])) / (0.5 + kC))
        cL1 = 0.0 if np.isinf(kL1) else min(e, (e + (b / 2) * cC) / (0.25 + kL1))
        cL2 = 0.0 if np.isinf(kL2) else min(e, (e + (b / 2) * cC) / (0.25 + kL2))
        new = np.array([cC, cL1, cL2])
        if np.abs(new - c).max() < 1e-12:
            break
        c = new
    return c

def complete_equilibrium(ks, iters=500):
    c = np.array([5.0, 5.0, 5.0])
    for _ in range(iters):
        new = np.array([0.0 if np.isinf(k) else min(e, (e + 0.5 * (c.sum() - c[i])) / (0.5 + k)) for i, k in enumerate(ks)])
        if np.abs(new - c).max() < 1e-12:
            break
        c = new
    return c

kappa = (1 / Q.set_index("pid")["eta_leontief"]).replace(np.inf, np.inf)
rows = []
for gid, members in Q.groupby("gid")["pid"]:
    ks = [kappa.get(p, np.nan) for p in members]
    if len(ks) != 3 or any(pd.isna(k) for k in ks):
        continue
    out = []
    for centre in range(3):
        leaves = [k for j, k in enumerate(ks) if j != centre]
        c = star_equilibrium(ks[centre], *leaves)
        out.append(dict(kC=ks[centre], nse=nse_star(*c), total=c.sum(), cC=c[0]))
    order = np.argsort(ks)                                      # lowest kappa = most prosocial
    cK = complete_equilibrium(ks)
    rows.append(dict(gid=gid, nse_best=out[order[0]]["nse"], nse_worst=out[order[2]]["nse"],
                     nse_mean=np.mean([o["nse"] for o in out]), nse_max=max(o["nse"] for o in out),
                     nse_complete=(3 * (e - cK.mean()) + 1.5 * cK.sum() - 45) / 22.5,
                     total_best=out[order[0]]["total"], total_worst=out[order[2]]["total"]))
T = pd.DataFrame(rows)
R["n_groups"] = len(T)
R["means"] = T[["nse_best", "nse_worst", "nse_mean", "nse_max", "nse_complete", "total_best", "total_worst"]].mean().to_dict()
m, p = signflip((T["nse_best"] - T["nse_worst"]).values)
R["best_minus_worst"] = dict(diff=m, p=p, share_groups_positive=float((T["nse_best"] > T["nse_worst"] + 1e-12).mean()))
m2, p2 = signflip((T["nse_mean"] - T["nse_complete"]).values)
R["star_mean_minus_complete"] = dict(diff=m2, p=p2)
R["most_prosocial_is_efficient"] = float((np.isclose(T["nse_best"], T["nse_max"])).mean())
log("Leontief counterfactual on %d groups (kappa from regular blocks):" % len(T))
log("  normalized SE: most prosocial at the centre %.3f | least prosocial at the centre %.3f | average assignment %.3f | complete network %.3f"
    % (R["means"]["nse_best"], R["means"]["nse_worst"], R["means"]["nse_mean"], R["means"]["nse_complete"]))
log("  best - worst assignment %+.4f (randomization p %.4f); best > worst in %.0f%% of groups; the most prosocial centre is the efficient choice in %.0f%% of groups"
    % (m, p, 100 * R["best_minus_worst"]["share_groups_positive"], 100 * R["most_prosocial_is_efficient"]))
log("  group total contribution: best assignment %.2f vs worst %.2f tokens" % (R["means"]["total_best"], R["means"]["total_worst"]))
log("  average star assignment - complete network: %+.4f (p %.3f)" % (m2, p2))
save_json(R, "29_key_player.json")
log.save()
