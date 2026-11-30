# NFL Big Data Bowl 2027: Combine Movement vs. In-Game Separation

Does how a wide receiver or cornerback moves in Combine change-of-direction and speed drills (short shuttle, 3-cone, 40-yard dash), measured from sensor tracking, predict regular-season separation (WR) or distance trailed after the break (CB)?

## Setup

Requires Python 3.14.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Source: [NFL Big Data Bowl 2027](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027) on Kaggle. Data is not committed.

1. Accept the competition rules on Kaggle.
2. Create an API token at https://www.kaggle.com/settings and save it to `~/.kaggle/kaggle.json`.
3. Download into `data/raw/`:

```bash
python -m src.download_data
```

## Reproduce results

Run from the repository root, in order:

```bash
python -m src.download_data      # ~490 MB download into data/raw/
python -m src.prepare_data       # clean -> data/processed/*.parquet, results/tables/data_cleaning_log.csv
python -m src.build_features     # Combine metrics + game outcomes -> player_features_{WR,CB}.parquet
python -m src.association        # correlation tests with bootstrap CIs -> results/tables/association_tests.csv
python -m src.train_evaluate     # nested-CV model comparison -> results/tables, results/figures, models/
python -m src.sensitivity        # smoothing / min-plays / leave-one-out checks -> results/figures/sensitivity.png
python -m src.confounding        # CB result adjusted for receiver quality and alignment
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb   # EDA charts
python -m pytest tests
```

Full run takes about 2 minutes on an Apple M5 laptop (excluding download).

## Approach

- **Combine inputs:** 40-yard dash (top speed, peak acceleration) and position skill drills (WR route drills, DB break drills): peak deceleration, speed kept through each cut, time to recover 80% of pre-cut speed. Position data is smoothed with a Savitzky-Golay filter (window 5 frames) before differentiating.
- **Movement score:** each metric is z-scored within drill, averaged across drills, re-standardized, then the five signed components are averaged. Higher = faster, quicker to accelerate and stop, keeps more speed through cuts, recovers sooner.
- **WR outcome:** regular-season separation at pass forward minus the average for the same route and man/zone coverage (`sep_over_expected`), min 50 routes.
- **CB outcome:** in man coverage, the CB is matched to the nearest tracked opposing route runner at the snap (within 8 yd, within 3 yd laterally). `trail_gain` = increase in CB-receiver distance in the 0.5 s after the receiver's sharpest cut, kept when the gap at the break is <= 5 yd. Min 10 plays.

## Evaluation design

Linked players per position are few (tens, not thousands), so a single train/val/test split would be noisy.

- **Test set:** 20% of players held out with a fixed seed, never used for tuning or model selection.
- **Validation:** nested repeated K-fold on the remaining 80% (outer 5-fold x 10 repeats for scoring, inner 3-fold grid search for tuning). Reported as mean and standard deviation.
- **Models:** mean-prediction baseline, linear regression, ridge, random forest, gradient boosting.
- **Metrics:** RMSE (primary), MAE, R², Spearman rank correlation (does a higher Combine score rank players correctly).
- **Outputs:** `results/tables/model_comparison_<tag>.csv`, per-fold CV scores, holdout predictions, figures in `results/figures/`, fitted models in `models/`.

All random seeds are set in `src/config.py`.

## Repository layout

```
data/raw/          original competition files (downloaded, not committed)
data/processed/    cleaned data produced by src/
notebooks/         EDA notebooks
src/               cleaning, feature, training, evaluation scripts
models/            saved models (not committed)
results/           figures and metric tables
docs/              build plan, course guidelines, decision log
```
