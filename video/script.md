# Day 13 · My fourth-down bot is 80% accurate. Here's why that's meaningless

## Short (~55 s)

| # | Time | Camera | On screen | Line |
| --- | --- | --- | --- | --- |
| 1 | 0-4s | HEAD | – | I built a bot that predicts NFL fourth downs. It's eighty-one percent accurate. That number is useless. |
| 2 | 4-14s | SCREEN | accuracy_is_meaningless.png, left matrix | Here's a bot that just says "kick" every single time. Seventy-seven percent accurate. It knows nothing. |
| 3 | 14-24s | SCREEN | the kappa and recall numbers highlighted | So measure what's beyond chance. Kappa: zero for the dumb bot, point-five for mine, point-seven-five for a better one. |
| 4 | 24-34s | SCREEN | cv_designs.png, the orange leak bar | And watch for leaks. Give it a stat measured after the snap and it's suddenly 99.7. It's seen the answer. |
| 5 | 34-44s | SCREEN | learning_and_drift.png, the bars rising | And the target moves. Coaches went for it 16% of the time in 2019. This year, 23. |
| 6 | 44-55s | HEAD | – | Monday Night Football. When someone tells you their model's accurate, ask: compared to what? Code's in my bio. |

## Walkthrough (~3.5 min)
1. **The data and the split (0:00-0:25).** Fourth downs 2019-2025, train on the past, test on 2025.
2. **The base rate (0:25-0:55).** The never-go bot; accuracy vs kappa vs balanced accuracy.
3. **ROC and PR (0:55-1:35).** What AUC means (Mann-Whitney); why PR is stricter with rare positives.
4. **Thresholds and calibration (1:35-2:15).** F1-chosen threshold on 2024; the reliability diagram; drift.
5. **CV designs and leakage (2:15-2:50).** Random vs grouped vs forward in time; the wpa/epa leak.
6. **Significance (2:50-3:30).** McNemar and the bootstrap: boosting beats logistic regression for real.
