# Prosocial giving in networked public goods games: analysis code

This repository contains every analysis of **Chapter 3 (the laboratory experiment)** of the
doctoral thesis *Altruism in Networked Public Good Games* by Emine Özge Yurdakurban
(Istanbul Technical University). The theory is in Chapter 2 of the thesis. This repository
holds the code that tests it on data from 222 participants in 74 groups of three, collected
in 13 laboratory sessions in November 2026.

The code is written so that **a reader who has never programmed can follow it**. Every script
starts with a plain-English explanation of what it does and why. Comments inside the code say
what each block does.

> **The data are not included.** The experimental records are personal data protected by the
> ethics approval of the study, and they stay with the author. The repository contains the code,
> the text logs, the summary results (aggregate numbers only) and the figures. To re-run the
> code, put the data files where `config.py` says (see *How to run* below).

---

## 1. The experiment in one paragraph

Each group of three plays a public goods game for 18 rounds. Every round, each player receives
15 tokens and decides how many to put into a common pool. The pool is multiplied by β = 1.5 and
shared among the players connected to the contributor. The connections form a **network**, and
every group plays three networks for six rounds each, in a randomized order:

* **Control**: everyone is linked to everyone (a complete network).
* **Cycle**: a ring of three players. With three players this is the same graph as Control, but
  it is presented differently. This tests whether presentation matters (hypothesis H2).
* **Star**: one **centre** is linked to two **leaves**, and the leaves are not linked to each other.

A player's position changes two "prices" of giving: the private cost of one token (θ) and how
many others benefit from it (Λ). The thesis model, a CES utility over private money and a
"moral good", predicts how contributions should differ across positions. Which differences
appear depends on the **elasticity of substitution σ** (σ = 0 is Leontief, σ = 1 is
Cobb–Douglas) and on the **impact weight λ** (does a person care about her act, λ = 0, or about
its effect on others, λ > 0?).

## 2. The main findings (details in the logs and in the thesis)

| Question | Result |
|---|---|
| Where in the CES family are participants? | At the **Leontief corner**: σ̂ ≈ 0.00 (s.e. 0.05), λ̂ = 0 (upper bound 0.04). Cobb–Douglas is rejected (LR = 316). |
| Is the average hiding types? | A latent-class model finds that about 91% of participants form one near-Leontief type (σ ≈ 0.10). Two small types (about 5% each) sit at the boundaries of the data. |
| Does the Cycle frame matter (H2)? | No. The difference is +0.21 tokens, statistically equivalent to zero within ±1 token. |
| Does the leaf give at least as much as the centre (H3)? | **No.** The centre gives 0.41 tokens more (one-sided p = 0.03). The result survives session-level inference. |
| What explains the centre's extra giving? | It is not in the model. It grows with experience (absent when the Star is played first) and is passed on from centre to centre ("norm transmission"). |
| Do people respond to neighbours (H6)? | Yes. The long-run response is 0.17 to 0.29 tokens per token, a range that contains the Leontief model's predicted slope (0.29). |
| Do more prosocial people give more (H1)? | Yes. +0.66 tokens per standard deviation of the questionnaire composite. |
| Does it matter who sits at the centre? | Yes. In the Leontief equilibrium, putting the most prosocial member at the centre raises normalized efficiency from 0.35 to 0.49. That gain is five times the observed star-vs-complete difference. |
| Do people follow a rule rather than a preference? | The Leontief best response is itself a conditional-cooperation rule. Out of sample it predicts as well as the best rule. |
| Is giving "altruistic" in the thesis's sense? | The impact weight is zero, so the altruism measure is 0, with an upper bound near 0.01. |

## 3. What is in the repository

```
config.py                 settings: file locations, design parameters, random seed
run_all.py                runs every script in order
requirements.txt          the Python packages needed
src/common.py             shared tools: data loading, randomization tests, equivalence tests,
                          wild cluster bootstrap, Holm correction, 2SLS with clustered errors
src/structural.py         the structural (model-based) likelihood: interval-censored model with
                          random intensities, latent-class version, cluster-robust covariance
scripts/                  the analysis, one step per file (see the table below)
outputs/logs/             what each script printed (plain text)
outputs/results/          the numbers each script produced (JSON / CSV, aggregates only)
outputs/figures/          the figures of Chapter 3
data/                     EMPTY in the public repository (see the note above)
```

### The scripts, in order

| Script | What it does |
|---|---|
| `00_prepare_data.py` | builds the decision-level and participant-level tables from the raw export |
| `01_descriptives.py` | sample description, contributions by position and over time |
| `02_h2_control_vs_cycle.py` | H2: does presentation (Control vs Cycle) matter? |
| `03_h3_h4_positions_tokens.py` | H3, H4: leaf vs centre, leaf vs regular, in tokens |
| `03b_h3_robustness.py` | H3 under alternative estimators (Tobit, ordered models, etc.) |
| `04_h7_log_odds.py` | H7: the log-odds moments D1, D2 and the model set they must lie in |
| `05_structural_estimation.py` | structural estimation of σ and λ; likelihood-ratio tests; profiles |
| `05b_structural_bootstrap.py` | group bootstrap of the structural estimates |
| `06_h6_strategic_complementarity.py` | H6: response to neighbours' giving |
| `07_h1_prosocial_intensity.py` | H1: giving and measured prosocial intensity |
| `08_h5_position_preference_threshold.py` | H5: the centre-vs-leaf intensity threshold |
| `09_network_and_efficiency.py` | network effects on giving and on social efficiency |
| `10_within_subject_validity.py` | checks of the within-subject (crossover) design |
| `11_robustness_multiple_testing.py` | Holm and Westfall–Young corrections, hurdle model, leave-one-session-out |
| `12_predictions_power_altruism.py` | model predictions for the design, power, out-of-sample fit, altruism bound |
| `13_centre_surplus_exploratory.py` | exploratory: where does the centre's extra giving come from? |
| `14_figures.py` | all figures |
| `15_measurement.py` | reliability and validity of the questionnaire measures |
| `16_composite_robustness.py` | H1 with alternative composite indices |
| `17_dynamic_panel_h6.py` | **new**: dynamic panel (Anderson–Hsiao, Arellano–Bond type) for H6 |
| `18_latent_class_structural.py` | **new**: latent types with type-specific σ |
| `19_income_expectations_structural.py` | **new**: current vs lagged vs no full income (Vuong tests) |
| `20_centre_shift_by_order.py` | **new**: the centre's surplus by Star order |
| `21_logit_choice_ces.py` | **new**: logit (quantal) choice model with CES utility |
| `22_random_effects_tobit.py` | **new**: positional effects in a random-effects two-limit Tobit |
| `23_nonnested_rules.py` | **new**: Leontief best response vs fixed-token and conditional-cooperation rules |
| `24_session_level_inference.py` | **new**: inference with 13 session clusters (wild bootstrap, exact tests) |
| `25_simulation_power_recovery.py` | **new**: simulated power and parameter recovery |
| `26_heterogeneity_positional_effects.py` | **new**: positional effects by gender, field, year, intensity, risk |
| `27_exploratory_family_decision_times.py` | **new**: multiple-testing correction for the exploratory family; decision times |
| `28_likert_factor_structure.py` | **new**: factor structure of the Likert scale; a direct visibility check |
| `29_key_player_counterfactual.py` | **new**: who should sit at the centre? Leontief equilibrium under each assignment |
| `30_paper_tables_figures.py` | extra numbers and the centre-role figure for the working paper (price elasticity, Leontief proportion, two-sided power table) |

### Analysis rule for decisions that were not entered

In one session (ckrw9p0v) the experimenter advanced participants who did not respond, and the software
recorded a contribution of zero for them: 69 of the 3,996 group-round entries, in two groups. Three of the
222 participants never completed the consent screen and entered no decision (54 entries); two others had
15 decisions advanced. The analysis uses one rule throughout:

- A recorded default is not a choice. Every statistic of contributions (means, group-level tests,
  regressions, fractional logit, structural likelihood) uses the 3,927 decisions entered by 219 participants.
  A participant's own lagged contribution is missing when her previous decision was not entered.
- The recorded zeros are what the partners observed and were paid on, so they stay in the partners'
  neighbourhood contributions, full income, earnings and observed history. No entered decision is dropped
  because a partner's decision was not entered; regressions include an indicator for such rounds.
- Statistics that need all three decisions of a group-round (social efficiency, within-group dispersion)
  use the group-rounds in which all three were entered (72 groups).
- Robustness: every result is re-estimated on the 72 groups in which every decision was entered.

## 4. How to run

1. Install Python 3.10 or newer, then the packages: `pip install -r requirements.txt`
2. Put the data files in place (available from the author on reasonable request,
   subject to the ethics approval):
   * `data/raw/experiment_data.xlsx`: the decision-level export from oTree
   * `data/raw/pagetimes/*.csv`: the oTree PageTimes files (decision times)
3. Run everything with `python run_all.py`, or one step with, for example,
   `python scripts/04_h7_log_odds.py`. Script 00 must run first. Some later scripts read
   the results of earlier ones (each script's header says which).

Total runtime is about two to three hours on a laptop. Most of that time goes to the structural
scripts (05, 05b, 18, 21, 25). Every random draw uses a fixed seed, so the results reproduce
exactly.

## 5. A short glossary

* **Giving share π**: the fraction of a player's full income spent on giving (θ·c / W).
* **Log odds**: log(π / (1 − π)). The model is linear in log odds, which makes it convenient.
* **Randomization (sign-flip) test**: compares the observed average difference with the
  averages obtained when the sign of each group's difference is flipped at random. It needs no
  assumption about the shape of the data.
* **TOST**: two one-sided tests. A small p-value shows that a difference is *practically zero*
  (inside a tolerance band), which is more than "not significant".
* **Clustered standard errors / wild cluster bootstrap**: ways to account for members of the
  same group (or session) influencing each other.
* **Likelihood-ratio (LR) test**: compares how well two nested models fit. Twice the difference
  in log likelihoods is compared with a chi-square distribution.
* **Fixed effects**: a separate intercept for each participant, so that only within-person
  changes are used.

## 6. Citation and contact

Yurdakurban, E. Ö. (2026). *Altruism in Networked Public Good Games*. PhD thesis, Istanbul
Technical University. Questions about the code: open an issue in this repository.

The analysis code was written with the help of Claude (Anthropic), an AI assistant, and was
checked by the author.
