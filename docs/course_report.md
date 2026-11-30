# Do Combine Movement Metrics Predict In-Game Separation? A Tracking-Data Study of NFL Wide Receivers and Cornerbacks

**Homework 10: Data Science End-to-End Project**
Author: Amin Weinman · Repository: `NFL_Big_Data/` (see `README.md` for exact reproduction commands)

---

## 1. Abstract

NFL teams spend heavily on scouting change-of-direction ability at the Scouting Combine, but stopwatch drill times measure only how long a drill took, not how a player moved. This project asks whether movement quality measured from Combine sensor tracking predicts regular-season performance for wide receivers (WR) and cornerbacks (CB). Using the NFL Big Data Bowl 2027 data (510 drafted players, 2023-2025 seasons, 17.3 million regular-season tracking frames), I computed five movement metrics from 10 Hz Combine tracking: top speed, peak acceleration, peak deceleration, speed kept through cuts, and time to recover after cuts. These were combined into one movement score. Game outcomes were route-adjusted separation at pass release (WR, n = 68) and ground lost to the covered receiver after his break (CB, n = 27). I compared a mean-prediction baseline against linear regression, ridge, random forest and gradient boosting using a fixed 20% player holdout and nested repeated cross-validation. No model reliably beat the baseline. For WRs, the best model (ridge) was 2.1% worse than baseline in cross-validated RMSE (0.244 vs 0.239 yards), and the movement score's correlation with separation was r = 0.12 (95% CI -0.11 to 0.34). The CB correlation (r = 0.43) ran opposite to expectation and vanished under other sample thresholds. The main takeaway is a well-supported null result: in this sample, Combine change-of-direction metrics do not transfer measurably to in-game separation.

## 2. Project description

**Problem and users.** Scouts and front offices use Combine drills to project how prospects will move in games. The 3-cone and short shuttle times compress an entire drill into one number. Since 2023 the Combine has recorded player-tracking data for every drill, so it is now possible to measure *how* a player accelerates, stops and cuts. If those movement traits predict on-field separation, a team could use them to rank prospects at the same position, or to set expectations for rookies before they have game film. If they do not, teams should not pay a premium for them.

**Question and target.** Does a player's Combine movement profile predict his regular-season separation?

| Position | Target variable | Definition | Better is |
|---|---|---|---|
| WR | `sep_over_expected` (yards) | Mean separation from nearest defender when the pass is thrown, minus the league average for the same route and man/zone coverage | Higher |
| CB | `trail_gain` (yards) | In man coverage, increase in distance to the covered receiver over the 0.5 s after the receiver's sharpest cut | Lower |

Task type: **regression** (one row per player).

**Success criteria.** The primary metric is RMSE in yards, evaluated with nested cross-validation and on a held-out set of players. A model counts as useful if it beats the mean-prediction baseline in cross-validated RMSE by a margin larger than one standard deviation of the fold-to-fold variation, and also beats it on the holdout. As a secondary criterion, Spearman rank correlation above about 0.3 between predicted and actual outcomes would be enough to help order prospects within a draft class.

**Related work.** Earlier studies of stopwatch Combine results found weak and position-dependent links to NFL performance (Kuzmits & Adams, 2008; Robbins, 2010). NFL Next Gen Stats publishes receiver separation as a game metric. Previous NFL Big Data Bowl competitions focused on in-game tracking only. The 2027 competition is the first to release Combine tracking alongside game tracking, so a direct test of transfer from Combine movement to game movement had not been possible with public data before.

## 3. Datasets used

All data comes from a single source: the NFL Big Data Bowl 2027 competition on Kaggle. Its files are joined on `nfl_id`.

| Item | What was found |
|---|---|
| Name and source | NFL Big Data Bowl 2027, provided by the NFL on Kaggle: <https://www.kaggle.com/competitions/nfl-big-data-bowl-2027>. Downloaded 2026-11-30 with `python -m src.download_data`. |
| Size | 9 CSV files, 2.3 GB on disk (table below). |
| Time period / coverage | NFL draft classes 2023-2025 (510 players). Combine tracking from each class's Combine. Game data for the 2023, 2024 and 2025 seasons, weeks 0-23 (preseason, regular season, postseason). Game tracking covers **only these 510 players**, about 1.3 tracked players per play. |
| Target variable | Derived (section 6). WR `sep_over_expected`: mean 0.02, SD 0.27, range -0.44 to 1.24 yd (n = 68). CB `trail_gain`: mean 0.27, SD 0.19, range -0.04 to 0.75 yd (n = 27). Continuous; no class balance applies. |
| Key columns | `combine_tracking`: `x`, `y` (yd), `s` (yd/s), `a` (yd/s²), `dir`, `drill_type`, `drill_name`, `attempt`, `time` at 10 Hz. `player_play`: `route_ran`, `separation_at_pass_forward`, `coverage_assignment`, `team_coverage_man_zone`. `game_tracking`: same kinematic columns plus `event` (e.g. `ball_snap`). `players`: `nfl_position`, draft pick. |
| License and permissions | Kaggle competition data. Use is limited to the terms on the competition's Rules tab. **[Confirm the exact terms on the Rules tab before submitting.]** |
| Known issues | (1) Game tracking includes only drafted-cohort players, so most covered receivers are untracked, which limits the CB outcome. (2) Short shuttle and 3-cone tracking exist for only about 20 WRs and 14 CBs with game data. (3) `separation_at_pass_forward` is missing on 12.4% of routes. (4) 107 game frames had physically implausible speed or acceleration. (5) Selection bias: only drafted players are included, and only players who earned snaps have outcomes. |

| File | Rows | Columns | Size |
|---|---:|---:|---:|
| combine_tracking.csv | 463,189 | 14 | 84 MB |
| combine_results.csv | 510 | 18 | <0.1 MB |
| players.csv | 510 | 10 | <0.1 MB |
| player_career_successes.csv | 510 | 9 | <0.1 MB |
| games.csv | 1,002 | 7 | <0.1 MB |
| player_play.csv | 314,197 | 64 | 147 MB |
| game_tracking_2023.csv | 3,665,443 | 12 | 336 MB |
| game_tracking_2024.csv | 7,827,944 | 12 | 718 MB |
| game_tracking_2025.csv | 11,160,903 | 12 | 1,023 MB |

**How the files were joined.** All files share `nfl_id`. Play-level files share `game_id` and `play_id`. Linkage for the final samples:

| Step | WR | CB |
|---|---:|---:|
| Players at position | 106 | 60 |
| With Combine tracking (40 or skill drills) and a regular-season outcome | 82 | 42 |
| Final sample after minimum plays (WR ≥ 50 routes, CB ≥ 10 matched plays) | **68** | **27** |

For CBs, 984 man-coverage plays were matched to a tracked opposing receiver, and 819 passed the quality filter described in section 5.

## 4. Exploratory data analysis

All charts are produced by `notebooks/01_eda.ipynb`.

**Chart 1: Separation depends heavily on route type.**
![Separation by route](../results/figures/eda_separation_by_route.png)
Average separation ranges from 2.6 yd on go routes to 6.4 yd on screens, while the spread between receivers is only 0.42 yd. Raw separation would therefore mostly measure a receiver's route mix. **Effect on modeling:** the WR target subtracts the route × man/zone average.

**Chart 2: Smoothing check and an example Combine cut.**
![Smoothing and cut](../results/figures/eda_smoothing_and_cut.png)
Top speed from smoothed positions agrees with the vendor's speed channel: median difference +0.02 yd/s, and 90% of runs fall between -0.04 and +0.14. The right panel shows a curl-route drill. The detector finds a 92° break where the receiver keeps 28% of his speed, followed by a near-stop turn back to the ball. **Effect on modeling:** confirms that the filter does not distort peaks and that cut detection captures real breaks.

**Chart 3: Player averages are noisy at small sample sizes.**
![Outcome vs sample size](../results/figures/eda_outcome_vs_sample.png)
Below the minimum-play thresholds, the spread of player averages roughly doubles (WR SD 0.65 vs 0.27 yd; CB SD 0.40 vs 0.19 yd). Much of that spread is noise, not skill. **Effect on modeling:** sets the minimum-play thresholds. Section 9 tests how sensitive the results are to them.

**Chart 4: Correlations between features and outcomes.**
![Correlations](../results/figures/eda_correlations.png)
Tracked top speed correlates strongly with the official stopwatch 40 time (r = -0.84 WR, -0.78 CB), which validates the tracking pipeline. The cut metrics correlate with each other (speed kept vs. recovery time, r = -0.60 WR) but are nearly independent of straight-line speed, so they add information the 40 does not. Every feature's correlation with the game outcome is weak (|r| ≤ 0.38). **Effect on modeling:** set the expectation of a small effect and argued for heavily regularized models.

## 5. Data preprocessing

Every step is in `src/prepare_data.py` and `src/build_features.py`. Row counts are logged in `results/tables/data_cleaning_log.csv`.

| Table | Step | Rows before | Removed | Rows after |
|---|---|---:|---:|---:|
| combine_tracking | Drop ball rows (`entity_type != PLAYER`) | 463,189 | 32,095 | 431,094 |
| combine_tracking | Missing x/y/s/a; duplicate frames; speed > 12 yd/s or accel > 15 yd/s² | 431,094 | 0 | 431,094 |
| player_play | Drop preseason and postseason | 314,197 | 64,928 | 249,269 |
| player_play | Drop plays nullified by penalty | 249,269 | 8,857 | 240,412 |
| player_play | Duplicate player-plays | 240,412 | 0 | 240,412 |
| game_tracking | Keep only frames of kept regular-season player-plays (all 3 seasons) | 22,654,290 | 5,371,031 | 17,283,259 |
| game_tracking | Missing values; duplicate frames | 17,283,259 | 0 | 17,283,259 |
| game_tracking | Speed > 12 yd/s or accel > 15 yd/s² (beyond the fastest recorded NFL speeds) | 17,283,259 | 107 | 17,283,152 |
| CB matched plays | Gap to receiver at the break > 5 yd (likely wrong receiver matched) | 984 | 165 | 819 |
| Player tables | Below minimum plays (WR 50, CB 10) | 82 / 42 | 14 / 15 | 68 / 27 |

**Other treatment:**
- **Smoothing.** Positions are smoothed with a Savitzky-Golay filter (window 5 frames, quadratic) before taking derivatives. Raw differencing of 10 Hz positions amplifies noise.
- **Missing values.** 6 WRs and 3 CBs have no tracked 40-yard dash, so their speed features are missing. These are imputed with the training-fold median *inside* the model pipeline, so held-out players never influence the imputer. Rows with a missing target are dropped.
- **Outliers.** Players with any component |z| > 3 are flagged (`outlier_flag`), not removed. Three WRs are flagged; all are real players with plausible values (e.g. one with a very high peak acceleration).
- **Encoding.** No categorical model inputs. Route type and coverage enter only through the target adjustment.
- **Scaling.** Within-drill z-scores for the movement metrics, plus `StandardScaler` inside the model pipeline.
- **Class imbalance.** Not applicable (regression).

## 6. Features created

| Feature name | How it was created | Why it should help |
|---|---|---|
| `top_speed` | Max of smoothed speed in the 40-yard dash (yd/s) | Separation on vertical routes depends on top-end speed |
| `peak_accel` | Max of d(speed)/dt in the 40 (yd/s²) | Burst off the line and out of breaks |
| `peak_decel` | Max deceleration in position skill drills (yd/s²) | Receivers must stop sharply to break; CBs must stop to mirror |
| `cut_speed_retention` | At each detected cut (heading change ≥ 30°), minimum speed through the cut divided by peak speed in the 2 s before; averaged over cuts | Keeping speed through a break is what creates separation |
| `cut_recovery_time` | Seconds from the slowest point of a cut until speed returns to 80% of the pre-cut peak | Faster recovery limits the defender's time to close |
| `z_*` (5 features above) | Mean per drill over attempts, z-scored within drill, averaged across drills, re-standardized across players | Drills differ in shape. Without the final re-standardization, the cut metrics (averaged over 8-13 drills) shrank to SD ≈ 0.3 and the 40 dominated |
| `movement_score` | Mean of the five z-scores, with recovery time sign-flipped so higher is always better | One number a scout can read: "how well he moves, relative to his position group" |
| `sep_over_expected` (WR target) | Separation at pass forward minus the mean for the same `route_ran` × `team_coverage_man_zone` across all tracked route runners | Removes route-mix and coverage confounding (Chart 1) |
| `trail_gain` (CB target) | Match the CB to the nearest opposing tracked route runner at the snap (≤ 8 yd away, ≤ 3 yd lateral offset). Find the receiver's sharpest cut. Gap 0.5 s after the cut minus gap at the cut | Directly measures ground lost when the receiver breaks |
| `receiver_sep_oe`, `gap_at_snap`, `gap_at_break` | Covered receiver's season separation over expected; CB-receiver distance at the snap and at the break | Possible confounders for the CB outcome (section 9) |

## 7. Methodology

**Pipeline.**

```mermaid
flowchart LR
    A[Kaggle CSVs<br/>data/raw] --> B[prepare_data.py<br/>clean + log removals]
    B --> C[combine_features.py<br/>smooth, kinematics, cut detection]
    B --> D[game_outcomes.py<br/>WR separation OE, CB trail gain]
    C --> E[build_features.py<br/>player tables WR / CB]
    D --> E
    E --> F[association.py<br/>correlation + bootstrap CI]
    E --> G[train_evaluate.py<br/>holdout + nested CV, 5 models]
    E --> H[sensitivity.py / confounding.py<br/>robustness]
    F --> I[results/tables, results/figures]
    G --> I
    H --> I
```

**Data split.** The sample is small (68 WR, 27 CB), so a single train/validation/test split would give very noisy estimates.
- **Test set:** 20% of players (14 WR, 6 CB), held out with a fixed seed (42). Never used for tuning or model selection.
- **Validation:** nested repeated K-fold on the remaining 80%. The outer loop is 5-fold × 10 repeats (50 scores per model). The inner loop is a 3-fold grid search for tuning. Tuning happens only on inner folds, so the outer scores are not optimistically biased.
- **Split unit:** players, not plays, so no player appears in both training and evaluation. The split is not time-based: each player has a single fixed Combine profile, and the target averages his career to date.

**Baseline.** Predict the training-set mean outcome for every player (`DummyRegressor`).

**Models tried.**

| Model | Why |
|---|---|
| Linear regression | Simplest interpretable model; tests a linear relationship directly |
| Ridge regression | Shrinkage for small n with correlated features (the cut metrics correlate at about -0.5 to -0.6) |
| Random forest | Captures nonlinearity and interactions (e.g. speed only matters above a threshold) |
| Gradient boosting | Strong general-purpose learner; shallow trees limit overfitting |

**Hyperparameter tuning.** Grid search in the inner 3-fold CV, scored on RMSE.
- Ridge `alpha` ∈ {0.1, 1, 10, 100}.
- Random forest (200 trees): `max_depth` ∈ {2, 3, None}, `min_samples_leaf` ∈ {3, 5}.
- Gradient boosting: `n_estimators` ∈ {50, 150}, `max_depth` ∈ {1, 2}, `learning_rate` ∈ {0.05, 0.1}.

**Evaluation metrics.**
- **RMSE (primary):** in yards, so it is directly interpretable, and it penalizes large misses.
- **MAE:** robust to the few extreme players.
- **R²:** variance explained relative to the mean.
- **Spearman ρ:** the scouting use case is ranking prospects, so rank order matters more than exact values.

**Additional statistical tests.**
- Pearson and Spearman correlation between `movement_score` and the outcome, with 5,000-sample bootstrap 95% CIs.
- Sensitivity to the smoothing window, the minimum-play threshold, and leaving out one score component.
- For CBs, a play-level OLS adjustment for confounders, with standard errors clustered by CB.

## 8. Hardware and software used

| Item | Details |
|---|---|
| Computer / platform | Personal laptop (MacBook), local execution |
| CPU and RAM | Apple M5, 10 cores (4 performance + 6 efficiency), 16 GB |
| GPU | None used |
| Operating system | macOS 26.6.2 |
| Language and libraries | Python 3.14.7; pandas 3.1.2, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, statsmodels 0.15.0, matplotlib 3.11.2, pyarrow 26.0.1, kagglehub 1.0.3 (full list in `requirements.txt`) |
| Training time | Final fit per model: < 0.3 s (table in section 9). Nested CV for all 5 models: about 41 s wall-clock for both positions combined |
| Total compute | About 1.5 minutes end to end, excluding download: cleaning 15 s, features about 5 s, models 41 s, sensitivity 23 s, notebook about 3 s |
| Cost | Free (local machine) |

## 9. Experiment results

### 9.1 First test: correlation of the movement score with the outcome

| Position | Predictor | n | Pearson r [95% CI] | Spearman ρ [95% CI] | Expected sign |
|---|---|---:|---|---|---|
| WR | movement_score | 68 | 0.12 [-0.11, 0.34] | 0.11 [-0.15, 0.34] | + |
| WR | top speed only | 62 | 0.25 [-0.04, 0.47] | 0.19 [-0.08, 0.42] | + |
| WR | stopwatch 40 time | 63 | -0.17 [-0.38, 0.08] | -0.15 [-0.38, 0.10] | − |
| CB | movement_score | 27 | 0.43 [-0.04, 0.75] | 0.42 [-0.02, 0.73] | − (lower trail = better) |

For WRs, the movement score shows no reliable association; its CI is centered near zero. For CBs, the estimate points the *wrong* way: better Combine movers lose more ground. Section 9.4 shows this result is not robust.

### 9.2 Model comparison (nested CV on the training players, then the holdout)

**WR** (train n = 54, test n = 14)

| Model | CV RMSE (mean ± SD) | CV MAE | CV Spearman | Test RMSE | Test MAE | Test Spearman | vs baseline (CV RMSE) | Fit time (s) | Size (KB) | Best params |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline (mean)** | **0.239 ± 0.033** | 0.200 | n/a | 0.386 | 0.237 | n/a | 0.0% | <0.01 | 1.3 | n/a |
| Ridge | 0.244 ± 0.036 | 0.206 | -0.05 | 0.377 | 0.230 | 0.35 | -2.1% | 0.02 | 1.5 | α = 100 |
| Gradient boosting | 0.252 ± 0.034 | 0.213 | 0.01 | 0.386 | 0.240 | 0.27 | -5.6% | 0.08 | 29.3 | lr 0.05, depth 1, 50 trees |
| Random forest | 0.252 ± 0.036 | 0.215 | -0.02 | 0.379 | 0.238 | 0.31 | -5.6% | 0.26 | 128.4 | depth 2, leaf 3 |
| Linear | 0.252 ± 0.042 | 0.214 | 0.01 | 0.357 | 0.217 | 0.49 | -5.7% | <0.01 | 1.5 | n/a |

**CB** (train n = 21, test n = 6)

| Model | CV RMSE (mean ± SD) | CV MAE | CV Spearman | Test RMSE | Test MAE | Test Spearman | vs baseline (CV RMSE) | Fit time (s) | Size (KB) | Best params |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Random forest | 0.188 ± 0.064 | 0.161 | 0.32 | 0.164 | 0.128 | -0.37 | +5.1% | 0.26 | 137.0 | depth 3, leaf 3 |
| Ridge | 0.191 ± 0.069 | 0.162 | 0.42 | 0.189 | 0.139 | -0.37 | +3.9% | 0.01 | 1.4 | α = 10 |
| **Baseline (mean)** | **0.198 ± 0.073** | 0.161 | n/a | **0.132** | 0.121 | n/a | 0.0% | <0.01 | 1.3 | n/a |
| Gradient boosting | 0.202 ± 0.063 | 0.175 | 0.21 | 0.154 | 0.124 | -0.26 | -1.6% | 0.10 | 109.8 | lr 0.05, depth 2, 150 trees |
| Linear | 0.215 ± 0.070 | 0.184 | 0.36 | 0.257 | 0.180 | -0.66 | -8.1% | <0.01 | 1.5 | n/a |

Cross-validated R² was negative for every model at both positions (WR -0.19 to -0.36; CB -1.0 to -2.4). In other words, no model explained more variance than predicting the mean. Full tables: `results/tables/model_comparison_{WR,CB}.csv`.

![CV error WR](../results/figures/cv_rmse_WR.png)
![CV error CB](../results/figures/cv_rmse_CB.png)

The boxplots show the 50 outer-fold RMSEs per model. For both positions, every model's distribution overlaps the baseline's almost completely.

![Actual vs predicted WR](../results/figures/actual_vs_pred_WR.png)

On the WR holdout, the best model's predictions are nearly flat around zero. The model has learned to predict roughly the mean, which is what you would expect if there is no signal. The WR test RMSE (0.39) is higher than the CV RMSE (0.24) because one holdout receiver has an extreme outcome (+1.24 yd, about 4.5 SD above the mean). The baseline and the models all miss him.

### 9.3 Is the CB result confounded?

Better athletes may be assigned to tougher receivers. I regressed play-level trail gain (819 plays) on four variables: covered-receiver quality, receiver draft pick, gap at the snap, and gap at the break. The model explains only 2.5% of the variance. Using the per-CB mean residual as an adjusted outcome barely changes the result (r = 0.43 → 0.41). Higher-scoring CBs do face better receivers (r = 0.36, 95% CI 0.05 to 0.63), so assignment is at most a partial explanation.

### 9.4 Robustness

![Sensitivity](../results/figures/sensitivity.png)

- **WR:** r stays between 0.06 and 0.16 across smoothing windows (3-9 frames) and minimum-play thresholds (25-200 routes). Every CI includes zero.
- **CB:** r swings from -0.01 to 0.43 as the minimum-play threshold moves from 5 to 20. The headline CB correlation is an artifact of one threshold choice, not a stable effect.
- **Leave one component out:** removing top speed drops the WR r from 0.12 to 0.03. Top speed is the only component with any WR signal, and even that signal is not statistically reliable (r = 0.25, CI -0.04 to 0.47).

### 9.5 Best model

**For WRs, no model beats the baseline.** The mean-prediction baseline has the lowest cross-validated RMSE (0.239). The best learned model, ridge, is 2.1% worse (0.244), a gap well within one fold-to-fold SD (0.033).

**For CBs, the random forest is 5.1% better than the baseline in CV** (0.188 vs 0.198). The gap is much smaller than the fold SD (0.064), and on the 6-player holdout the forest is 24% *worse* than the baseline (0.164 vs 0.132).

The success criterion (beating the baseline by more than one CV SD and on the holdout) is **not met for either position**.

## 10. Conclusion

**Answer to the question.** In this sample, no: Combine movement metrics derived from tracking do not measurably predict regular-season separation for WRs or CBs.
- **WR:** the movement score explains essentially none of the variation in route-adjusted separation (r = 0.12, CI includes zero). No model beat predicting the average.
- **CB:** the apparent relationship ran opposite to expectation and disappeared under reasonable alternative sample thresholds.

**What I learned.**
1. The tracking pipeline itself works: tracked top speed matches the stopwatch 40 (r = -0.84), and smoothing preserves peak values.
2. Cut quality in drills is a separate trait from straight-line speed. That separate trait does not, however, carry over to games in this sample.
3. Controlling for confounders matters: route mix alone creates a 3.8-yard spread in raw separation.
4. With 27-68 players, nested CV with confidence intervals was essential. A single train/test split would have produced a misleading CB "win" or a misleading WR "loss" depending on the seed.

**Were the success criteria met?** No. That is a valid finding: it suggests teams should not give significant weight to drill-based cut metrics when projecting separation.

**Next steps.**
1. **More data.** Each new draft class adds about 35 WRs and 20 CBs. The full 22-player tracking from standard Big Data Bowl releases would let the CB outcome use every covered receiver, not only drafted ones, increasing the CB sample several-fold.
2. **Better targets.** Model separation at the moment of the break (not at pass release), and measure per-route-type separation. A receiver's cut quality may matter on in-breaking routes but not on go routes.
3. **Deployment idea.** Do not deploy as a predictor. The top-speed component could still be shown as a descriptive scouting stat next to the stopwatch 40, with explicit uncertainty bands.

## 11. References and appendix

**Data**
- NFL. *NFL Big Data Bowl 2027*. Kaggle, 2026. <https://www.kaggle.com/competitions/nfl-big-data-bowl-2027>. Accessed 2026-11-30.

**Papers**
- Kuzmits, F. E., & Adams, A. J. (2008). The NFL Combine: Does it predict performance in the National Football League? *Journal of Strength and Conditioning Research*, 22(6), 1721-1727.
- Robbins, D. W. (2010). The National Football League (NFL) Combine: Does normalized data better predict performance in the NFL draft? *Journal of Strength and Conditioning Research*, 24(11), 2888-2899.
- Savitzky, A., & Golay, M. J. E. (1964). Smoothing and differentiation of data by simplified least squares procedures. *Analytical Chemistry*, 36(8), 1627-1639.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
- Seabold, S., & Perktold, J. (2010). statsmodels: Econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference*.

**Libraries:** pandas, NumPy, SciPy, scikit-learn, statsmodels, matplotlib, pyarrow, kagglehub (versions in section 8).

**Appendix A: Reproduction.** Commands in `README.md`. Seed 42 is set in `src/config.py`, and all thresholds live there too.

**Appendix B: Decision log.** `docs/decision_log.md` records every scope change, threshold, and result, including the change from shuttle/3-cone to skill drills. That change was made because shuttle and 3-cone linked fewer than 30 players per position.

**Appendix C: Output tables.**

| Table | File |
|---|---|
| Cleaning log | `results/tables/data_cleaning_log.csv` |
| Sample linkage | `results/tables/sample_linkage.csv` |
| Correlation tests | `results/tables/association_tests.csv` |
| Model comparison | `results/tables/model_comparison_{WR,CB}.csv` |
| Per-fold CV scores | `results/tables/cv_folds_{WR,CB}.csv` |
| CB confounding | `results/tables/cb_confounding.csv`, `cb_trail_play_model.csv` |
| Sensitivity | `results/tables/sensitivity.csv` |
