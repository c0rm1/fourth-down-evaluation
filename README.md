# Why my fourth-down bot's accuracy is meaningless

**What a club would do with this:** every vendor model arrives with an accuracy figure. This repo is the checklist an analyst runs before believing one: base rates, confusion matrices, ROC and PR curves, calibration, the right cross-validation design, leakage, and a significance test. It's all on one real model: a bot that predicts whether an NFL coach will go for it on fourth down.

## Question

Can a model learn NFL coaches' fourth-down decisions (go for it vs punt or kick) from the pre-snap situation? And what does it take to show that honestly?

## Data

nflverse play-by-play 2019 to 2025 (`fetch.py`). There are 27,661 fourth downs with a decision and a win-probability estimate. The target is **go = pass or run** (fakes included); punts and field goals are 0.

- **Features:** distance to go, field position, score differential, clock (game and half), quarter, pre-snap win probability, timeouts, home/away, the spread from the offence's side, and season.
- **Split by time:** train 2019 to 2023 (19,667 plays), validate 2024 (to choose the threshold), test **2025 to date** (3,997 plays).

## Results (`python run.py`)

![Accuracy is meaningless](figures/accuracy_is_meaningless.png)

| 2025 test | Accuracy | Precision | Recall | F1 | κ | AUC | AP | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Bot A: never go for it** | **76.7%** | – | 0% | 0 | 0.00 | 0.500 | 0.23 | – |
| Logistic regression, threshold 0.26 | 80.7% | 0.56 | 0.77 | 0.65 | 0.52 | 0.883 | 0.69 | 0.113 |
| Gradient boosting, threshold 0.28 | 90.6% | 0.77 | 0.85 | 0.81 | 0.75 | 0.963 | 0.89 | 0.066 |

1. **The base rate is the trap.** Coaches kicked on 77% of 2025's fourth downs, so a bot that never says "go" is 77% accurate. The logistic model is 81% accurate. That sounds like a model, but it's 4 points above knowing nothing. Kappa (agreement beyond chance) and recall show the real gap: 0.00 → 0.52 → 0.75.
2. **ROC vs PR.** When positives are rare, the PR curve is the stricter test. Average precision 0.89 against a 0.23 base rate (`figures/precision_recall.png`).
3. **Thresholds are a choice.**
   - At the default 0.5, the logistic model catches only 49% of the go-for-its.
   - Choosing the threshold on 2024 data (max F1 → 0.26) lifts recall to 77% and costs accuracy (84% → 81%).
   - So accuracy even moves the wrong way as the model gets more useful.
4. **Calibration.**
   - Both models' probabilities are trustworthy: expected calibration error 0.023 (logistic) and 0.029 (boosting).
   - On average, though, they predict fewer go-for-its than happened (21 to 23% predicted vs 23.3% actual). Coaches keep getting braver (16% in 2019 → 23% in 2025), and a model trained on the past lags behind (`figures/learning_and_drift.png`).
5. **Cross-validation design and leakage** (`figures/cv_designs.png`):

   | Design | AUC |
   | --- | ---: |
   | Random 5-fold | 0.955 |
   | Grouped by game | 0.955 (no within-game leak here) |
   | Forward in time, 2025 | 0.963 |
   | Adding post-snap `wpa`/`epa` | **0.997** |

   The last row is a model that has seen the answer: those columns are measured after the play.
6. **Is boosting really better?**
   - McNemar's test at threshold 0.5: boosting is right where logistic is wrong 380 times, the reverse only 114 times. χ² = 142, p ≈ 10⁻³³.
   - A paired bootstrap of the AUC difference: +0.080, 95% CI 0.070 to 0.090.
   - So yes. The trees find interactions (e.g. distance to go × field position × clock) that a linear model can't.
7. **Learning curve.** AUC climbs from 0.90 with 250 plays to 0.96 with all 19,667, and is still rising slowly.

## Limitations

- This predicts what coaches *do*, not what they *should* do. A "should" model needs conversion probabilities and the value of each outcome, which is the next project.
- 2025 is a partial season.
- `season` as a feature lets the model follow the trend but not extrapolate it.

## Exam corner (COMP47490, the evaluation lecture)

- **κ = (p_o − p_e) / (1 − p_e).** For Bot A: p_o = 0.767, p_e = 0.767 (it always agrees with the majority class), so κ = 0.
- **AUC two ways:** the trapezoid under the ROC curve equals the Mann-Whitney statistic P(score of a random go > score of a random kick). Both are implemented in `fourth/metrics.py` and checked against scikit-learn in the tests.
- **McNemar:** only the disagreements count. χ² = (|b₀₁ − b₁₀| − 1)² / (b₀₁ + b₁₀) on 1 df.
- **Leakage:** any feature that isn't known at decision time.

## Run it

```
pip install -r requirements.txt
python fetch.py     # once, needs internet
python run.py       # ~15 s
pytest
```
