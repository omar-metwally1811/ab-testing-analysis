# 🎮 A/B Testing Analysis — Cookie Cats Gate Placement

**Should a mobile game force players to wait at level 30 or level 40?**
A complete, statistically rigorous analysis of a real A/B test with **90,188 players**.

![Retention by variant](figures/01_retention.png)

## TL;DR

| Metric | gate_30 (control) | gate_40 (treatment) | Difference | p-value | Verdict |
|---|---|---|---|---|---|
| **Day-7 retention** (primary) | 19.02% | 18.20% | **−0.82 pp** (95% CI −1.33 to −0.31) | **0.0016** | gate_40 is worse |
| Day-1 retention | 44.82% | 44.23% | −0.59 pp (95% CI −1.24 to +0.06) | 0.074 | not significant |
| Game rounds (median) | 17 | 16 | mean diff −0.04 (CI −1.35 to +1.29) | 0.051 (Mann-Whitney) | not significant |

**Recommendation: keep the gate at level 30.** Moving it to level 40 cuts 7-day retention by about **4.3% in relative terms**. The Bayesian analysis gives a **99.9% probability** that gate_30 retains players better.

## The experiment

Cookie Cats is a puzzle game. At certain levels players hit a *gate* and must wait or pay to continue. New players were randomly assigned to have the first gate at **level 30** or **level 40**. For each player we know:

| Column | Meaning |
|---|---|
| `version` | `gate_30` or `gate_40` |
| `sum_gamerounds` | game rounds played in the first 14 days |
| `retention_1` / `retention_7` | did the player come back 1 / 7 days after installing? |

## Method

1. **Data quality:** removed one user with an impossible ~50,000 rounds.
2. **Sample-ratio-mismatch (SRM) check:** chi-square test on group sizes.
3. **Retention:** two-proportion z-test with 95% confidence intervals, validated against `statsmodels`, plus a **Bayesian Beta-Binomial** model (P(B > A) and expected loss).
4. **Engagement:** heavily skewed, so a **Mann-Whitney U test** and a **bootstrap CI** of the mean.
5. **Power analysis:** minimum detectable effect for this sample size.
6. **Segments:** where does the effect come from?
7. **Peeking simulation:** shows why stopping a test early inflates false positives.

## Findings in detail

### Day-7 retention drops with the later gate
![Bootstrap](figures/02_bootstrap_retention7.png)

The bootstrap distributions barely overlap, and in **100% of resamples** gate_30 retains better.

### The drop is concentrated in players who reach the gate
![Segments](figures/04_segments.png)

Players who played **40–100 rounds** (they passed both gate positions) show the biggest gap: **33.1% vs 29.5%**. Players who never reach level 30 behave the same in both groups, as expected. A plausible explanation is that an earlier break **delays boredom**: players who are forced to pause come back fresher.

### Engagement
![ECDF](figures/03_game_rounds_ecdf.png)

The number of rounds played is almost identical, so the change affects *whether players return*, not how much they play in the first two weeks.

### Was the test powerful enough?
With ~45k users per group the test can detect a Day-7 change of **0.74 pp** (α = 0.05, power = 80%). The observed effect (0.82 pp) is just above that, so it is detectable but not large.

### ⚠️ Caveat: sample-ratio mismatch
The groups have 44,699 vs 45,489 users (49.6% / 50.4%). The SRM test gives **p = 0.0085**, so the split is slightly off from 50/50. The imbalance is small (0.4 pp) and the effect direction is consistent across every check above, but in a real company I would **ask the engineering team to verify the assignment logic** before shipping a decision.

### Why you shouldn't peek
![Peeking](figures/05_peeking.png)

In a simulated A/A test (no real difference), checking the results 20 times and stopping at the first p < 0.05 raises the false-positive rate from 5% to about **23%**. Decide the sample size first, then analyse once.

## Run it

```bash
pip install -r requirements.txt
python -m src.analysis      # writes results.json and figures/
pytest                      # 6 tests for the statistics module
```

## Project structure

```
├── data/cookie_cats.csv     # 90,189 players
├── src/stats.py             # z-test, SRM, bootstrap, Bayesian, power, peeking simulation
├── src/analysis.py          # end-to-end analysis + figures
├── tests/test_stats.py      # checks against statsmodels and textbook values
├── figures/                 # all charts
└── results.json             # every number quoted above
```

## Skills shown
Hypothesis testing · confidence intervals · Bayesian inference · bootstrap · non-parametric tests · power analysis · experiment design · data visualization

---
*Dataset: Cookie Cats A/B test by Tactile Entertainment, as published in DataCamp's "Mobile Games A/B Testing" project.*
