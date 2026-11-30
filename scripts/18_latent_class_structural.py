"""
18_latent_class_structural.py -- STEP 18 (new): are there different TYPES of participants?

WHY: the structural estimate in step 5 places the AVERAGE participant at the
Leontief corner (sigma close to 0). An average can hide a mixture: for example,
most people could be perfect complementers while a minority behave like
Cobb-Douglas agents (sigma = 1) or even like substituters (sigma > 1). The
individual sigma_i of step 4 are very noisy (each rests on 18 decisions), so we
use a latent class model instead: the data decide how many types there are and
what each type's sigma is, while each person's type stays uncertain.

MODELS
  K = 1 : the model of step 5 (one sigma for everyone)
  K = 2, K = 3 : two or three types, each with its own sigma and mean intensity
  K = 2 with sigma fixed at 0 and 1 : "Leontief types versus Cobb-Douglas types";
          the estimated share of Cobb-Douglas types answers directly how many
          participants behave as the Cobb-Douglas model assumes.
Number of types is chosen by BIC (Bayesian information criterion: fit penalized
by the number of parameters; lower is better) and AIC.

Then: who belongs to which type? Posterior membership probabilities are related
to gender, field, the questionnaire composite and the donation share.

Runtime: roughly 10-20 minutes.
OUTPUT  outputs/logs/18_latent_class.txt, outputs/results/18_latent_class.json,
        data/derived/18_posterior_membership.csv (participant level: stays private, never uploaded)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.common import load, Log, save_json, read_json
from src.structural import Model, LatentClassModel, numerical_hessian_se

warnings.filterwarnings("ignore")
D, Q = load()
base = Model(D[D["adv_dec"] == 0])
log = Log("18_latent_class.txt")
R = {}
N = base.nsub
ll1 = read_json("05_structural.json")["A"]["free"]["loglik"]
k1 = 8                                                     # free parameters of the one-type model
R["K1"] = dict(loglik=ll1, k=k1, BIC=-2 * ll1 + k1 * np.log(N), AIC=-2 * ll1 + 2 * k1)
log("K = 1 (step 5): logL %.2f, BIC %.1f, AIC %.1f" % (ll1, R["K1"]["BIC"], R["K1"]["AIC"]))

def report(tag, model, res):
    shared, mus, sigmas, shares = res.parts
    k = len(res.x)
    se = numerical_hessian_se(model.negloglik, res.x)
    n_sh = len(LatentClassModel.SHARED)
    se_sig_free = list(se[n_sh + model.K:n_sh + model.K + model.n_free_sigma])
    se_sig = [np.nan if v is not None else se_sig_free.pop(0) for v in model.fixed]
    order = np.argsort(sigmas)                              # list types from lowest to highest sigma
    out = dict(loglik=res.ll, k=k, BIC=-2 * res.ll + k * np.log(N), AIC=-2 * res.ll + 2 * k,
               types=[dict(sigma=float(sigmas[j]), se_sigma=float(se_sig[j]), mu=float(mus[j]), share=float(shares[j])) for j in order],
               tau=float(np.exp(shared[0])), s=float(np.exp(shared[1])))
    post = model.posterior(res.x)[:, order]
    out["mean_max_posterior"] = float(post.max(1).mean())    # how sharply people are classified (1 = perfectly)
    log("%s: logL %.2f, BIC %.1f, AIC %.1f | " % (tag, res.ll, out["BIC"], out["AIC"]) +
        "; ".join("type %d: sigma %.3f (s.e. %s), mu %.2f, share %.3f" % (i + 1, t["sigma"], "fixed" if np.isnan(t["se_sigma"]) else "%.3f" % t["se_sigma"], t["mu"], t["share"])
                  for i, t in enumerate(out["types"])) + " | mean max posterior %.2f" % out["mean_max_posterior"])
    return out, post

# --- Two types, both sigmas free ----------------------------------------------------
m2 = LatentClassModel(base, 2)
r2 = m2.fit([dict(mus=[-1.5, -0.8], sigmas=[-0.2, 0.6]), dict(mus=[-1.0, -1.4], sigmas=[0.0, 1.0]),
             dict(mus=[-1.2, -1.2], sigmas=[-0.5, 0.3], logits=[-1.0])])
R["K2"], post2 = report("K = 2 (free sigmas)", m2, r2)

# --- Three types ------------------------------------------------------------------------
m3 = LatentClassModel(base, 3)
r3 = m3.fit([dict(mus=[-1.5, -1.0, -1.2], sigmas=[-0.4, 0.1, 0.8], logits=[0.0, -1.0]),
             dict(mus=[-1.2, -1.2, -1.2], sigmas=[-0.2, 0.3, 1.2], logits=[0.5, -0.5])])
R["K3"], post3 = report("K = 3 (free sigmas)", m3, r3)

# --- Leontief types versus Cobb-Douglas types ----------------------------------------------
m01 = LatentClassModel(base, 2, fixed_sigmas=[0.0, 1.0])
r01 = m01.fit([dict(mus=[-1.2, -1.2], logits=[-1.0]), dict(mus=[-1.4, -0.8], logits=[-2.0])])
R["K2_fixed_0_1"], post01 = report("K = 2 (sigma fixed at 0 and 1)", m01, r01)

best = min(["K1", "K2", "K3"], key=lambda k: R[k]["BIC"])
R["best_by_BIC"] = best
R["best_by_AIC"] = min(["K1", "K2", "K3"], key=lambda k: R[k]["AIC"])
log("Preferred number of types: BIC -> %s, AIC -> %s" % (best, R["best_by_AIC"]))

# --- Who is in which type? ---------------------------------------------------------------
# p_main_type: probability of belonging to the larger type of the two-type model;
# p_cd_type:   probability of being a Cobb-Douglas type in the 'sigma = 0 or 1' model.
main = int(np.argmax([t["share"] for t in R["K2"]["types"]]))     # the larger of the two types
P = pd.DataFrame({"sid": range(N), "p_main_type": post2[:, main], "p_cd_type": post01[:, 1]})
pid_of = base.S.groupby("sid")["pid"].first()
P["pid"] = pid_of.loc[P["sid"]].values
P["gid"] = base.gid
P = P.merge(Q[["pid", "female", "stem", "hass", "z_comp3", "dict_share", "risk"]], on="pid", how="left")
P.to_csv(config.DERIVED / "18_posterior_membership.csv", index=False)       # participant level: kept out of GitHub
R["membership"] = {}
for col in ["p_main_type", "p_cd_type"]:
    d = P.dropna(subset=["female", "stem", "hass", "z_comp3", "dict_share"])
    m = smf.ols(f"{col} ~ female + stem + hass + z_comp3 + dict_share", d).fit(cov_type="cluster", cov_kwds={"groups": d["gid"]})
    R["membership"][col] = {k: dict(coef=m.params[k], se=m.bse[k], p=m.pvalues[k]) for k in ["female", "stem", "hass", "z_comp3", "dict_share"]}
    R["membership"][col]["mean"] = float(P[col].mean())
    R["membership"][col]["share_above_half"] = float((P[col] > 0.5).mean())
    log("Who is in the %s group (mean posterior %.3f; %.1f%% above 1/2):" % (col, P[col].mean(), 100 * (P[col] > 0.5).mean()),
        {k: "%+.3f (p %.2f)" % (v["coef"], v["p"]) for k, v in R["membership"][col].items() if isinstance(v, dict)})
save_json(R, "18_latent_class.json")
log.save()
