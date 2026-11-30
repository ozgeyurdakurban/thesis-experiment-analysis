"""
25_simulation_power_recovery.py -- STEP 25 (new): power and parameter recovery by simulation.

WHY: step 12 computed power from normal approximations. Here we go one step
further and SIMULATE whole experiments from the estimated structural model,
keeping everything that is known about the real data: the same participants,
groups, positions, block order, rounds, full incomes, decision noise and spread
of intensities (all from step 5). Only sigma and lambda are changed. For each
alternative (sigma, lambda) we simulate many experiments and record how often our
tests reject. This answers two questions:

  1. POWER: if the truth were sigma = 0.2 (say), how likely would we have been to
     reject the Leontief corner? This tells us which part of the CES family the
     data can really rule out. The moments D1 and D2 are estimated exactly as in
     step 4 (fractional logit with participant fixed effects), and the decision
     rule uses the standard errors of the real data.
  2. RECOVERY: when the truth is known, do our estimators find it? (bias check)
     - the fractional-logit moments of step 4;
     - the simple participant-level moments (log odds of each person's pooled
       share), which turn out to be biased with only 2-4 decisions per position;
     - the full structural maximum-likelihood estimator (fewer repetitions,
       because each fit takes a few seconds).

Simplification: simulated contributions use the observed full incomes W. In the
real game W would itself respond to the different contributions; holding it
fixed isolates the price channel that identifies sigma.

Runtime: about 20-40 minutes.
OUTPUT  outputs/logs/25_simulation_power_recovery.txt, outputs/results/25_simulation.json,
        outputs/results/25_power_grid.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.common import load, Log, save_json, read_json, LOG2, fractional_logit_fe
from src.structural import Model, BASE_FIX

warnings.filterwarnings("ignore")
D, Q = load()
log = Log("25_simulation_power_recovery.txt")
R = {}
rng = np.random.default_rng(25)
P5 = read_json("05_structural.json")["A"]["free"]

S = D[D["adv_dec"] == 0].copy().reset_index(drop=True)
sid = pd.factorize(S["pid"])[0]
n_people = sid.max() + 1
gid_codes = pd.factorize(S["gid"])[0]
group_of_person = pd.Series(gid_codes).groupby(sid).first().values
n_groups = group_of_person.max() + 1
th, W, Lm1 = S["theta"].values, S["W"].values, S["Lam"].values - 1
pos3 = S["pos3"].map({"regular": 0, "center": 1, "periphery": 2}).values
shift = (P5["g_b2"] * (S["block_index"] == 2) + P5["g_b3"] * (S["block_index"] == 3)
         + P5["g_round"] * (S["block_round"] - 3.5)).values

def simulate(sigma, lam):
    """One simulated experiment: integer contributions for every decision."""
    # keep the regular members' average giving where it was estimated
    mu = P5["mu"] + (1 - P5["sigma"]) * np.log(0.5) - (1 - sigma) * np.log(0.5 / (1 + lam))
    z = rng.standard_normal(n_people)[sid]                   # person intensity draws
    latent = (mu + P5["tau"] * z + (1 - sigma) * (np.log(th) - np.log1p(lam * Lm1)) + shift
              + P5["s"] * rng.standard_normal(len(S)))
    share = 1 / (1 + np.exp(-latent))
    return np.clip(np.round(share * W / th), 0, 15)

J4 = read_json("04_h7.json")["fractional_logit"]
SE_D1, SE_D2 = J4["se_D1"], J4["se_D2"]                  # standard errors of the real data
Xfl = np.column_stack([S["leaf"], S["centre"], S["cyc"], (S["block_index"] == 2) * 1.0,
                       (S["block_index"] == 3) * 1.0, S["block_round"]]).astype(float)

def statistics(c):
    """Moments D1, D2 as in step 4 (and the simple person-level version), and the H3 group test."""
    # (a) fractional logit with participant fixed effects (people who never give are left out, as in step 4)
    gives = np.bincount(sid, c, n_people) > 0
    keep = gives[sid]
    b = fractional_logit_fe(th[keep] * c[keep] / W[keep], Xfl[keep], sid[keep])
    D1, D2 = b[1] - 0.5 * b[2], b[0] - 0.5 * b[2]
    # (b) simple participant-level moments: log odds of each person's pooled share at each position
    sums_c, sums_w = np.zeros((n_people, 3)), np.zeros((n_people, 3))
    np.add.at(sums_c, (sid, pos3), c)
    np.add.at(sums_w, (sid, pos3), W)
    sh = np.array([0.5, 0.5, 0.25]) * sums_c / sums_w
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = np.where((sh > 0) & (sh < 1), np.log(sh / (1 - sh)), np.nan)
    d1, d2 = lo[:, 1] - lo[:, 0], lo[:, 2] - lo[:, 0]
    ok = ~np.isnan(d1) & ~np.isnan(d2)
    G = pd.DataFrame({"g": group_of_person[ok], "d1": d1[ok], "d2": d2[ok]}).groupby("g").mean()
    # (c) token differences by group (H3: leaf - centre)
    cc, nn = np.zeros((n_groups, 3)), np.zeros((n_groups, 3))
    np.add.at(cc, (gid_codes, pos3), c)
    np.add.at(nn, (gid_codes, pos3), 1)
    m = cc / np.maximum(nn, 1)
    lmc = (m[:, 2] - m[:, 1])[nn[:, 1] > 0]
    t_h3 = stats.ttest_1samp(lmc, 0)
    return dict(D1=D1, D2=D2, sigma_fl=1 + D2 / LOG2, D1_person=G["d1"].mean(), D2_person=G["d2"].mean(),
                rej_corner=abs(D2 + LOG2) > 1.96 * SE_D2,             # two-sided test of D2 = -log 2
                rej_lambda0=D1 < -1.645 * SE_D1,                      # one-sided: D1 < 0 reveals lambda > 0
                rej_d1_positive=D1 > 1.645 * SE_D1,                   # the pattern found in the real data
                rej_h3_positive=(t_h3.statistic > 0) and (t_h3.pvalue / 2 < 0.05),
                rej_h3_negative=(t_h3.statistic < 0) and (t_h3.pvalue / 2 < 0.05),
                leaf_minus_centre=lmc.mean())

# --- 1. Power grid ---------------------------------------------------------------------
rows = []
REPS = 400
for lam in [0.0, 0.25, 1.0]:
    for sigma in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0]:
        sims = pd.DataFrame([statistics(simulate(sigma, lam)) for _ in range(REPS)])
        g1, g2 = np.log((1 + 1.5 * lam) / (1 + lam)), np.log((2 + lam) / (1 + lam))
        rows.append(dict(lam=lam, sigma=sigma, true_D1=(sigma - 1) * g1, true_D2=(sigma - 1) * g2,
                         mean_D1=sims["D1"].mean(), sd_D1=sims["D1"].std(), mean_D2=sims["D2"].mean(), sd_D2=sims["D2"].std(),
                         mean_sigma_fl=sims["sigma_fl"].mean(), mean_D1_person=sims["D1_person"].mean(),
                         mean_D2_person=sims["D2_person"].mean(),
                         power_reject_corner=sims["rej_corner"].mean(), power_lambda_positive=sims["rej_lambda0"].mean(),
                         prob_D1_positive=sims["rej_d1_positive"].mean(),
                         power_h3_leaf_more=sims["rej_h3_positive"].mean(), size_h3_leaf_less=sims["rej_h3_negative"].mean(),
                         mean_leaf_minus_centre=sims["leaf_minus_centre"].mean()))
        r = rows[-1]
        log("lambda %.2f sigma %.2f: D2 true %.3f, FL mean %.3f (s.d. %.3f), person-level mean %.3f | D1 true %.3f, FL mean %.3f, person-level %.3f | "
            "P(reject corner) %.3f | P(detect D1 < 0) %.3f | P(D1 > 0 'detected') %.3f | P(leaf > centre detected) %.3f | leaf - centre %.2f"
            % (lam, sigma, r["true_D2"], r["mean_D2"], r["sd_D2"], r["mean_D2_person"], r["true_D1"], r["mean_D1"], r["mean_D1_person"],
               r["power_reject_corner"], r["power_lambda_positive"], r["prob_D1_positive"], r["power_h3_leaf_more"], r["mean_leaf_minus_centre"]))
grid = pd.DataFrame(rows)
grid.to_csv(config.RESULTS / "25_power_grid.csv", index=False)
R["grid"] = grid.to_dict("records")

# Smallest sigma (lambda = 0) at which the corner is rejected with at least 80% probability
g0 = grid[grid["lam"] == 0]
above = g0[g0["power_reject_corner"] >= 0.8]
R["sigma_80pct_power"] = float(above["sigma"].min()) if len(above) else None
log("Smallest sigma (lambda = 0) detected with >= 80%% power: %s" % R["sigma_80pct_power"])

# --- 2. Recovery by the full structural estimator ----------------------------------------
R["mle_recovery"] = []
for sigma in [0.0, 0.25, 1.0]:
    est = []
    for rep in range(8):
        Ssim = S.copy()
        Ssim["contribution"] = simulate(sigma, 0.0)
        M = Model(Ssim)
        f = M.fit(BASE_FIX, starts=[{"sigma": 0.3}])
        est.append(f.q["sigma"])
    est = np.array(est)
    R["mle_recovery"].append(dict(true_sigma=sigma, mean=float(est.mean()), sd=float(est.std(ddof=1)), estimates=est.tolist()))
    log("Structural MLE recovery: true sigma %.2f -> mean estimate %.3f (s.d. over 8 simulated experiments %.3f)" % (sigma, est.mean(), est.std(ddof=1)))
save_json(R, "25_simulation.json")
log.save()
