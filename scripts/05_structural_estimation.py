"""
05_structural_estimation.py -- STEP 5: where in the CES family do participants lie? (research question RQ4)

We estimate the structural model of src/structural.py by maximum likelihood.
  (A) the model of Chapter 2 (no centre shift)
  (B) the same model plus a shift psi for the star centre, which the model does
      not contain; this shows whether sigma depends on the centre's extra giving
For each we estimate: sigma free; the CES domain (sigma >= 0, lambda >= 0);
Cobb-Douglas (sigma = 1); Leontief (sigma = 0, lambda = 0). Likelihood-ratio (LR)
tests compare them. Profile likelihoods trace the fit as one parameter varies.

Runtime: roughly 15 minutes.
OUTPUT  outputs/logs/05_structural_estimation.txt, outputs/results/05_structural.json, outputs/results/05_profile.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.common import load, Log, save_json
from src.structural import Model, BASE_FIX, chibar_p

warnings.filterwarnings("ignore")
D, Q = load()
M = Model(D[D["adv_dec"] == 0])
log = Log("05_structural_estimation.txt")
log("Structural model: %d participants, %d decisions" % (M.nsub, len(M.S)))
out, profiles = {}, []
c95, c90 = stats.chi2.ppf(.95, 1), stats.chi2.ppf(.90, 1)

for tag, extra in [("A", {}), ("B", {"psi": None})]:
    fix = dict(BASE_FIX)
    if "psi" in extra:
        fix.pop("psi")                                   # let psi be estimated
    lam0 = {k: v for k, v in fix.items()}                # lambda fixed at (practically) zero
    free_lam = {k: v for k, v in fix.items() if k != "log_lam"}
    f_free = M.fit(lam0, starts=[{"sigma": -0.3}, {"sigma": 0.3}, {"sigma": 1.2}])
    f_pos = M.fit(lam0, bounds={"sigma": (0.0, None)}, starts=[{"sigma": 0.1}, {"sigma": 1.0}])
    f_cd = M.fit(dict(lam0, sigma=1.0))                  # Cobb-Douglas
    f_le = M.fit(dict(lam0, sigma=0.0))                  # Leontief
    f_ces = M.fit(free_lam, bounds={"sigma": (0.0, None), "log_lam": (-30.0, 5.0)},
                  starts=[{"sigma": .1, "log_lam": -3}, {"sigma": .5, "log_lam": 0.0}, {"sigma": .05, "log_lam": -8}, {"sigma": 1.5, "log_lam": 1.0}])
    se = M.hessian_se(f_free, lam0)
    q = f_free.q
    res = dict(free=dict(sigma=q["sigma"], se_sigma=se["sigma"], mu=q["mu"], tau=float(np.exp(q["log_tau"])), s=float(np.exp(q["log_s"])),
                         phi=float(1 / (1 + np.exp(-q["logit_phi"]))), g_b2=q["g_b2"], g_b3=q["g_b3"], g_round=q["g_round"],
                         psi=q["psi"], se_psi=se.get("psi", np.nan), loglik=f_free.ll),
               ces_domain=dict(sigma=f_ces.q["sigma"], lam=float(np.exp(f_ces.q["log_lam"])), loglik=f_ces.ll),
               loglik_cobb_douglas=f_cd.ll, loglik_leontief=f_le.ll, loglik_sigma_nonneg=f_pos.ll,
               leontief=dict(mu=f_le.q["mu"], tau=float(np.exp(f_le.q["log_tau"])), s=float(np.exp(f_le.q["log_s"]))))
    res["LR_sigma1"] = 2 * (f_free.ll - f_cd.ll)
    res["p_sigma1"] = float(stats.chi2.sf(res["LR_sigma1"], 1))
    res["LR_sigma0"] = 2 * (f_pos.ll - f_le.ll)
    res["p_sigma0"] = chibar_p(res["LR_sigma0"])          # boundary test
    res["LR_lambda0"] = 2 * (f_ces.ll - f_pos.ll)
    res["p_lambda0"] = chibar_p(res["LR_lambda0"])        # boundary test
    if tag == "B":
        res["LR_psi0"] = 2 * (f_free.ll - out["A"]["free"]["loglik"])
        res["p_psi0"] = float(stats.chi2.sf(res["LR_psi0"], 1))
    # Profile likelihood of sigma (lambda = 0) and of lambda (sigma = 0)
    for sg in np.round(np.arange(-0.4, 1.21, 0.1), 2):
        profiles.append(dict(spec=tag, kind="sigma|lam=0", value=float(sg), loglik=M.fit(dict(lam0, sigma=float(sg))).ll))
    for lm in (1e-4, .01, .025, .05, .1, .2, .3, .5, 1.0, 2.0):
        profiles.append(dict(spec=tag, kind="lam|sigma=0", value=lm, loglik=M.fit(dict(free_lam, sigma=0.0, log_lam=float(np.log(lm)))).ll))
    # 95% profile interval for sigma and one-sided 95% upper bound for lambda
    dev_sigma = lambda sg: 2 * (f_free.ll - M.fit(dict(lam0, sigma=float(sg))).ll) - c95
    res["ci_sigma_profile"] = [brentq(dev_sigma, -0.8, q["sigma"], xtol=1e-4), brentq(dev_sigma, q["sigma"], 0.9, xtol=1e-4)]
    dev_lam = lambda l_: 2 * (f_ces.ll - M.fit(dict(free_lam, sigma=0.0, log_lam=float(l_))).ll) - c90
    res["lambda_upper_bound_sigma0"] = float(np.exp(brentq(dev_lam, np.log(1e-4), np.log(5.0), xtol=1e-4)))
    out[tag] = res
    log("\n[%s] %s" % (tag, "model of Chapter 2" if tag == "A" else "with a centre shift psi"))
    log("  sigma (lambda = 0) = %.4f (Hessian s.e. %.3f); psi = %.3f; logL %.2f" % (q["sigma"], se["sigma"], q["psi"], f_free.ll))
    log("  CES domain: sigma %.4f, lambda %.4f | logL Leontief %.2f | logL Cobb-Douglas %.2f" % (f_ces.q["sigma"], np.exp(f_ces.q["log_lam"]), f_le.ll, f_cd.ll))
    log("  LR sigma = 1: %.1f (p %.2g); LR sigma = 0: %.3f (p %.3f); LR lambda = 0: %.3f (p %.3f)"
        % (res["LR_sigma1"], res["p_sigma1"], res["LR_sigma0"], res["p_sigma0"], res["LR_lambda0"], res["p_lambda0"]))
    log("  95%% profile interval for sigma [%.3f, %.3f]; one-sided 95%% bound on lambda %.4f"
        % (*res["ci_sigma_profile"], res["lambda_upper_bound_sigma0"]))
    if tag == "B":
        log("  LR psi = 0: %.2f (p %.4f)" % (res["LR_psi0"], res["p_psi0"]))

pr = pd.DataFrame(profiles)
pr["deviance"] = 2 * (pr.groupby(["spec", "kind"])["loglik"].transform("max") - pr["loglik"])
pr.to_csv(config.RESULTS / "05_profile.csv", index=False)
save_json(out, "05_structural.json")
log.save()
