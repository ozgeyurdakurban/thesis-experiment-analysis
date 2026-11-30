"""
20_centre_shift_by_order.py -- STEP 20 (new): does the centre's surplus change with experience?

Step 5 (specification B) added one extra parameter psi: a shift in the centre's
log odds of giving that the model does not predict. Here psi is allowed to
differ by the block in which the Star was played:

  psi1 : the Star was the FIRST block (no experience of the game yet)
  psi2 : the Star was the SECOND block
  psi3 : the Star was the THIRD (last) block

If the surplus came from learning to "lead by example" (visibility, step 13), it
might grow with experience; if it reflected initial confusion about the price of
giving, it should shrink. Likelihood-ratio tests compare
  (i)  psi1 = psi2 = psi3 (one common shift, specification B),
  (ii) psi1 = psi2 = psi3 = 0 (no shift, specification A).
The estimate of sigma is reported as well.

OUTPUT  outputs/logs/20_centre_shift_by_order.txt, outputs/results/20_centre_shift_by_order.json
"""
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load, Log, save_json, read_json
from src.structural import Model, BASE_FIX, NAMES, numerical_cov

warnings.filterwarnings("ignore")
D, Q = load()
M = Model(D[D["adv_dec"] == 0])
log = Log("20_centre_shift_by_order.txt")
R = {}
J5 = read_json("05_structural.json")
fix = {k: v for k, v in BASE_FIX.items() if k not in ("psi1", "psi2", "psi3")}
f = M.fit(fix, starts=[{"sigma": 0.05, "psi1": 0.1, "psi2": 0.1, "psi3": 0.1}, {"sigma": 0.3}])
se = M.hessian_se(f, fix)
R["estimates"] = {k: dict(value=f.q[k], se=se[k]) for k in ["sigma", "psi1", "psi2", "psi3", "g_b2", "g_b3", "g_round"]}
R["loglik"] = f.ll
llA, llB = J5["A"]["free"]["loglik"], J5["B"]["free"]["loglik"]
R["LR_equal_shifts"] = 2 * (f.ll - llB)
R["p_equal_shifts"] = float(stats.chi2.sf(R["LR_equal_shifts"], 2))
R["LR_no_shift"] = 2 * (f.ll - llA)
R["p_no_shift"] = float(stats.chi2.sf(R["LR_no_shift"], 3))
log("sigma %.3f (s.e. %.3f)" % (f.q["sigma"], se["sigma"]))
for k in ["psi1", "psi2", "psi3"]:
    log("%s = %.3f (s.e. %.3f, z %.2f)" % (k, f.q[k], se[k], f.q[k] / se[k]))
log("LR test psi1 = psi2 = psi3: %.2f (p %.3f) | LR test all zero: %.2f (p %.4f)"
    % (R["LR_equal_shifts"], R["p_equal_shifts"], R["LR_no_shift"], R["p_no_shift"]))
# Trend: is the shift larger when the Star comes later? (contrast psi3 - psi1, with the full covariance)
free = [n for n in NAMES if n not in fix]
V = numerical_cov(lambda x: M.negloglik(x, fix), f.x)
i1, i3 = free.index("psi1"), free.index("psi3")
diff = f.q["psi3"] - f.q["psi1"]
se_diff = float(np.sqrt(V[i1, i1] + V[i3, i3] - 2 * V[i1, i3]))
R["psi3_minus_psi1"] = dict(value=diff, se=se_diff, p=float(2 * stats.norm.sf(abs(diff / se_diff))))
log("psi3 - psi1 = %.3f (s.e. %.3f, p %.3f)" % (diff, se_diff, R["psi3_minus_psi1"]["p"]))
save_json(R, "20_centre_shift_by_order.json")
log.save()
