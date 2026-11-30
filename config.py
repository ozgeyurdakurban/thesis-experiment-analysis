"""
config.py -- one place for every setting the analysis uses.

If you are new to code: a "configuration file" is simply a list of named
values (file locations and fixed numbers) that the other scripts read.
Changing a value here changes it everywhere, so nothing is typed twice.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Where things are stored
# ---------------------------------------------------------------------------
# ROOT is the folder that contains this file (the top of the repository).
ROOT = Path(__file__).resolve().parent

# The raw experimental data are NOT part of the public repository (they are
# kept privately by the author). To run the code, place the files here:
#   data/raw/experiment_data.xlsx      the decision-level data exported from oTree
#   data/raw/pagetimes/*.csv           oTree "PageTimes" files (decision times)
RAW_XLSX = ROOT / "data" / "raw" / "experiment_data.xlsx"
PAGETIMES_DIR = ROOT / "data" / "raw" / "pagetimes"

# Intermediate data sets created by script 00 (also kept out of the public repo,
# because they contain participant-level records).
DERIVED = ROOT / "data" / "derived"

# Results that ARE shared: text logs, summary numbers (JSON) and figures.
# They contain only aggregate statistics, never individual records.
LOGS = ROOT / "outputs" / "logs"
RESULTS = ROOT / "outputs" / "results"
FIGURES = ROOT / "outputs" / "figures"
for folder in (DERIVED, LOGS, RESULTS, FIGURES):
    folder.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 2. Parameters of the experiment (they never change across sessions)
# ---------------------------------------------------------------------------
GROUP_SIZE = 3          # n: every group has three players
ENDOWMENT = 15.0        # e: tokens each player receives in every round
BETA = 1.5              # beta: productivity of the common pool
ROUNDS = 18             # 3 networks x 6 rounds each

# Each position in a network faces two "prices" (Chapter 2, Table tab:gen_prices):
#   theta  = private cost of giving one token (1 - marginal per-capita return)
#   Lambda = impact multiplier: 1 + benefit one token gives to the neighbours
# "regular" means a member of the complete network (Control) or of the
# three-player cycle (Cycle), which is the same graph when n = 3.
THETA = {"control": 0.50, "cycle": 0.50, "center": 0.50, "periphery": 0.25}
LAMBDA_MULT = {"control": 2.0, "cycle": 2.0, "center": 2.5, "periphery": 1.5}

# ---------------------------------------------------------------------------
# 3. Settings for the statistical procedures
# ---------------------------------------------------------------------------
SEED = 20261129             # random seed, so every random draw is reproducible
N_SIGNFLIP = 100_000        # draws in the group-level randomization tests
N_WILD = 999                # draws in the wild cluster bootstrap
