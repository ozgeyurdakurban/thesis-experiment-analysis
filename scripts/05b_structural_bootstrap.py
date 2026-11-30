"""
05b_structural_bootstrap.py -- group (cluster) bootstrap of the structural estimates.

WHY: the Hessian standard errors of script 05 treat each participant's decisions
as independent once her intensity is known. Members of a group influence each
other, so we also compute standard errors by re-sampling whole GROUPS with
replacement and re-estimating the model each time.

USAGE   python scripts/05b_structural_bootstrap.py A 200     (model of Chapter 2)
        python scripts/05b_structural_bootstrap.py B 200     (with the centre shift psi)
Runtime: about 30-60 minutes for 200 repetitions.
OUTPUT  outputs/results/05b_bootstrap_<spec>.csv and a summary in outputs/logs/05b_structural_bootstrap_<spec>.txt
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.common import load, Log
from src.structural import Model, BASE_FIX

warnings.filterwarnings("ignore")
spec = sys.argv[1] if len(sys.argv) > 1 else "A"
n_boot = int(sys.argv[2]) if len(sys.argv) > 2 else 200
D, Q = load()
M = Model(D[D["adv_dec"] == 0])
fix = dict(BASE_FIX)
if spec == "B":
    fix.pop("psi")
base = M.fit(fix, starts=[{"sigma": 0.05}])
rng = np.random.default_rng(101 if spec == "A" else 202)
groups = np.unique(M.gid)
rows = []
for b in range(n_boot):
    draw = rng.choice(groups, len(groups))                         # groups drawn with replacement
    counts = pd.Series(draw).value_counts()
    weights = pd.Series(M.gid).map(counts).fillna(0).values       # how often each person's group was drawn
    r = M.fit(fix, starts=[dict(base.q)], weights=weights)
    rows.append(dict(rep=b, sigma=r.q["sigma"], psi=r.q["psi"]))
B = pd.DataFrame(rows)
B.to_csv(config.RESULTS / f"05b_bootstrap_{spec}.csv", index=False)
log = Log(f"05b_structural_bootstrap_{spec}.txt")
log("%s: %d repetitions; sigma bootstrap s.e. %.3f, 95%% interval [%.3f, %.3f]; psi s.e. %.3f, 95%% interval [%.3f, %.3f], share psi <= 0: %.3f"
    % (spec, len(B), B["sigma"].std(), B["sigma"].quantile(.025), B["sigma"].quantile(.975),
       B["psi"].std(), B["psi"].quantile(.025), B["psi"].quantile(.975), (B["psi"] <= 0).mean()))
log.save()
