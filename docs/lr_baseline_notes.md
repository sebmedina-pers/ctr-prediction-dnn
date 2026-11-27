# LR baseline: study notes

Notes on the logistic regression baseline in `notebooks/02_logistic_regression_baseline.ipynb`: what it does, why each choice was made, and the pitfalls we found along the way. Written for interview prep.

## 1. Setup

- **Data:** the first 1,000,000 labeled rows of Criteo `train.txt`: a label, 13 integer features `I1..I13` and 26 hashed categorical features `C1..C26`.
- **Split:** 80/10/10 **in time order, with no shuffling.** The file is ordered chronologically, so this simulates training on past traffic and predicting future traffic.

  | split | rows | row ids | CTR |
  |---|---|---|---|
  | train | 800,000 | 0 – 799,999 | 25.6% |
  | val | 100,000 | 800,000 – 899,999 | 25.2% |
  | test | 100,000 | 900,000 – 999,999 | 25.0% |

- **Every preprocessing parameter is learned on train only** and then frozen for val and test. That covers clip thresholds, means, stds and vocabularies.
- **No class weights or resampling.** We want calibrated probabilities, and reweighting the classes would distort them.

## 2. Numeric preprocessing

| Features | Steps |
|---|---|
| I1, I3–I13 (non-negative counts) | clip to [0, train p99.9] → `log1p` → standardize → NaN→0, plus an `I{k}_missing` flag |
| I2 (has real negative values) | standardize → NaN→0, plus an `I2_missing` flag |
| All | assert every final value is finite |

**Why each step:**

- **Clip at p99.9:** caps extreme outliers so a single huge count can't dominate a coefficient.
- **`log1p`:** the counts are heavily right-skewed. LR is linear in its inputs, and the effect of a count on click odds tends to grow with its order of magnitude (1 vs 10 vs 100), not with its raw value. All count features get it, instead of only those a skew threshold picks: "counts get log1p" is simpler to defend than a tuned threshold.
- **No clamp or log for I2:** clamping to 0 would erase real negative values, and `log1p(x)` is undefined for x ≤ −1.
- **Standardize** (mean and std from the non-missing train values):
  - L2 regularization depends on scale. With `C=1.0`, every coefficient gets the same penalty, so features need comparable scales for that to be fair.
  - The `saga` solver converges faster on standardized inputs.
  - The DNN needs standardization anyway, so the same numeric inputs keep the comparison clean.
  - Strictly, after log1p the features are already in a small range (about 0–12), so it isn't required. It's cheap and standard, though, and skipping it raises follow-up questions.
- **NaN stays NaN through every step.** Missing values are never turned into fake numbers halfway through the pipeline.

## 3. Missing values: sentinel vs flag

### The rule
> Sentinels work for trees. Linear models need an explicit missing indicator, or binning with a "missing" bucket.

### Why a sentinel fails for LR
LR gives each numeric feature **one slope** `w`, so its contribution is `w × x`. Whatever number you substitute for missing becomes just another point on that line:

```
missing (sentinel −1) → w × (−1)
```

- **Missing gets no effect of its own.** Its effect is fixed by the slope learned from real values. If users with missing data actually click *more*, LR can't represent that without distorting `w` for every real value.
- **Missing collides with real values.** For I1, a real 0 standardizes to −0.853, right next to −1. The model sees "missing" and "zero clicks" as almost the same.
- **The root cause is linearity, not standardization.** Raw −1, −1 after standardizing, 999 or the median all have the same problem; standardization only changes where the sentinel lands.

### Why the flag works
```
real value → w × z + w_missing × 0
missing    → w × 0 + w_missing × 1
```

- **Missing gets its own learned weight** `w_missing`, with any size and sign.
- **Real values keep `w` to themselves,** including real zeros.
- **Fill 0 = the train mean,** so missing rows don't pull on `w` either way. Once there's a flag, 0 vs −1 barely matters (the flag weight can absorb a constant shift), but 0 is cleaner and interacts better with L2.

### Real zero ≠ missing (I1 example)
Train values for I1: clip at 102.1, mean 0.816, std 0.957 (in log1p space).

| Raw I1 | clip | log1p | standardized | `I1` | `I1_missing` |
|---|---|---|---|---|---|
| 0 (real zero) | 0 | 0.000 | −0.853 | −0.853 | 0 |
| 5 | 5 | 1.792 | 1.020 | 1.020 | 0 |
| 500 | 102.1 | 4.636 | 3.993 | 3.993 | 0 |
| NaN (unknown) | NaN | NaN | NaN | **0** | **1** |

The old pipeline filled NaN with −1 *before* the transforms: −1 → clipped to 0 → log1p(0) = 0. **That made missing identical to a real zero.** The new pipeline keeps the two apart.

### Why missingness matters in Criteo
Values are missing often (I12 77%, I1 and I10 42%), and whether a value is missing is itself predictive.

### Alternative: binning
Bucket each numeric feature into quantile bins plus a "missing" bin, then one-hot encode. Every bin gets its own weight, which also captures non-linear effects. This is the classic CTR approach for LR, and a stronger baseline if needed.

## 4. Categorical features

- Missing values → `__MISSING__`.
- Categories seen fewer than `MIN_FREQ = 10` times in train → `__OTHER__`. Unseen categories in val/test → `__OTHER__`.
- One-hot encoded into a sparse matrix. With the numeric columns, that gives **63,637 features** in total.
- There's no target encoding, which avoids the leakage risk.
- In the DNN, these same vocabularies become **embedding indices** instead of one-hot columns.

## 5. Results

| Split | Model | LogLoss | ROC-AUC | PR-AUC | ECE | Cal. ratio |
|---|---|---|---|---|---|---|
| Val | Constant CTR | 0.5646 | 0.500 | 0.252 | 0.0038 | 1.015 |
| Val | LR, first version (missing filled first) | 0.4704 | 0.772 | 0.548 | — | — |
| Val | **LR, current** | **0.4626** | **0.782** | **0.564** | 0.0069 | 1.018 |
| Test | **LR, current** | **0.4611** | **0.782** | **0.562** | 0.0070 | 1.014 |
| Train | LR, current | 0.4453 | 0.807 | 0.607 | 0.0097 | 1.000 |

- The gain from the first version to the current one comes from **two changes together**: missing flags, and log1p on all count features. Their individual effects weren't measured.
- Val and test agree closely, so performance holds on later traffic.

### Overfitting check
The train–val gap is +0.025 ROC-AUC and −0.017 LogLoss. That's **mild and expected** for LR with about 63k one-hot columns and `C=1.0`. The ways to reduce it would be a lower `C` or a higher `MIN_FREQ`, but that's tuning, and this baseline is meant to stay simple.

## 6. Calibration

Predicted CTRs feed into bidding and ranking, so **probabilities have to be accurate, not just well ordered.**

### What each metric measures
| Metric | Ranking | Calibration |
|---|---|---|
| ROC-AUC / PR-AUC | yes | **no**: multiply every prediction by 2 and AUC doesn't change |
| LogLoss | yes | yes, but mixed together in one number |
| ECE | no | yes |
| Calibration ratio | no | yes, overall level only |

- **ECE (expected calibration error):** the gap between mean predicted CTR and observed CTR in each bin, averaged with each bin's row count as the weight.
  - It uses **10 equal-frequency bins**. CTR predictions cluster at low values, so fixed-width bins (0–0.1, …, 0.9–1.0) would leave the top bins nearly empty.
  - Implementation detail: the bin edges come from quantiles computed by hand. `pd.qcut` turns constant predictions into NaN without raising an error.
- **Calibration ratio:** mean predicted CTR / observed CTR. 1.0 is perfect; 1.05 means the model overpredicts clicks by 5%. It's the first number ad teams check, because a ratio off 1.0 means overbidding or underbidding.

### Pitfall: the constant model has a *better* ECE than LR
Val ECE is 0.0038 for the constant model and 0.0069 for LR. That **doesn't** mean the constant model is better calibrated in any useful sense:
- A constant prediction puts every row into a single bin, so ECE only checks whether the overall CTR is right.
- LR has to be right at *every* prediction level (6%, 30%, 85%, …), and it's off by less than one percentage point on average.
- **ECE rewards predictions that carry no information.** Never report it alone: read it next to LogLoss and AUC.

> "Calibration metrics alone can't compare models with different resolution. A constant predictor is perfectly calibrated and useless. I use LogLoss to compare models, and ECE plus the calibration ratio to check that the winning model's probabilities can be used directly."

**Formal version, the Brier score decomposition:** Brier = reliability (calibration error) − resolution (how informative the predictions are) + uncertainty. The constant model has near-zero reliability error but **zero resolution**. LR has a small reliability error and much higher resolution.

### A calibration ratio of ~1.02 on val is drift, not the model
The constant model shows almost the same ratio (1.015), because CTR falls from 25.6% in train to 25.2% in val over time. Both models learned train's base rate and overpredict slightly on later traffic. On train, LR's ratio is 1.000, since the intercept matches the train base rate. In production, this is why CTR models get retrained often or recalibrated.

## 7. Comparing with the DNN

### Same test set
The split is deterministic (first 1M rows, time order, no shuffle), so the DNN scores **exactly the same rows** as long as it uses the same loading and split code.

### Save predictions, not (just) the model
The LR notebook writes `outputs/lr_baseline_predictions.csv.gz` with the columns `row_id, split, y, p_lr` (val and test, 200k rows).
- Every metric can be computed from predictions: the current ones, the bootstrap, and any added later.
- A saved model would also need the whole preprocessing pipeline and the same split to rebuild `X_test`, and pickle files are tied to the sklearn version.
- The notebook reloads the file and checks it reproduces every reported metric.
- The file is gitignored; rerunning the LR notebook recreates it.

### Rules for a fair comparison
1. Before comparing, **assert that the DNN's `y_val` / `y_test` equal the saved `y` column.** This catches any drift in loading or splitting.
2. Use the **same numeric preprocessing and `MIN_FREQ` vocabularies**, so the only difference is embeddings vs one-hot. Then any gain comes from the model, not the inputs.
3. Use the **same metrics:** LogLoss, ROC-AUC, PR-AUC, ECE and calibration ratio.
4. **Tune on val only** (epochs, embedding size, early stopping) and **score test once.** Otherwise test turns into a second validation set.
5. **Paired bootstrap on the test AUC difference:** resample the test rows, recompute both AUCs, and look at the spread of the difference. This tells you whether a gap like 0.785 vs 0.782 is real.
6. A strong baseline matters. If LR were held back by a preprocessing flaw, the DNN's improvement would look larger than it is ("did you just beat a broken baseline?").
7. DNNs trained with log loss are often **worse calibrated** than LR, so check ECE and the calibration ratio, not only AUC.

## 8. Bugs found along the way

- **`log1p(-1) = -inf`, a train/serve skew bug.** The fit step clipped values to ≥ 0 before `log1p`, but the transform step didn't. The −1 missing sentinel became `-inf`, and `LogisticRegression.fit` failed with "Input X contains infinity." **Lesson:** fit and transform must share the same code path. That's why the notebook now has a single `pre_standardize()` used by both.
- **Imputing before transforming** made missing identical to a real zero (section 3).
- **`pd.qcut` with constant predictions** produced all-NaN bins without any error, which would have made ECE NaN.
- **Hidden warnings:** the notebook hides `ConvergenceWarning`, and `saga` with `max_iter=100` may not fully converge. That's acceptable for a baseline, but worth mentioning if asked.
- **Fail loudly:** the final matrices are checked for NaN/inf and the notebook raises an error. Nothing like `np.nan_to_num` silently patches bad values.

## 9. One-liners for the interview

- "I split in time order because the data is ordered by time; shuffling would leak future traffic into training."
- "All preprocessing parameters come from train only and are frozen for val and test."
- "Sentinels work for trees; linear models need a missing indicator, because one slope can't give missing its own effect."
- "I standardize so L2 penalizes every feature equally and the solver converges, and because the DNN needs it anyway."
- "AUC measures ranking, ECE and the calibration ratio measure whether the probabilities can be trusted, and LogLoss mixes both. For CTR I report all three."
- "A constant predictor can have a better ECE than a real model, so ECE is only meaningful next to a ranking metric."
- "I compare the DNN to LR on identical test rows using saved predictions, with a paired bootstrap on the AUC difference, and I score test only once."
