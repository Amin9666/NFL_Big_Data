import argparse

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED, FIGURES, MODEL_FEATURES, MODELS, POSITIONS, RANDOM_SEED, TABLES, TARGETS
from src.modeling import compare_models

OKABE_ITO = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]


def plot_cv_rmse(cv: pd.DataFrame, order: list[str], title: str, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    data = [cv.loc[cv.model == m, "rmse"] for m in order]
    box = ax.boxplot(data, orientation="horizontal", patch_artist=True, tick_labels=order)
    for patch, color in zip(box["boxes"], OKABE_ITO[1:]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_xlabel("RMSE across outer CV folds (lower is better)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_actual_vs_predicted(holdout: pd.DataFrame, target: str, model: str, title: str, path) -> None:
    y, p = holdout[target], holdout[f"pred_{model}"]
    lo, hi = np.nanmin([y.min(), p.min()]), np.nanmax([y.max(), p.max()])
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y, p, color=OKABE_ITO[5], s=40)
    ax.plot([lo, hi], [lo, hi], color=OKABE_ITO[0], linestyle="--", linewidth=1, label="perfect prediction")
    ax.set_xlabel(f"Actual {target}")
    ax.set_ylabel(f"Predicted {target}")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(features_path, target: str, features: list[str], tag: str) -> pd.DataFrame:
    df = pd.read_parquet(features_path).dropna(subset=[target])
    summary, cv, fitted, holdout = compare_models(df, features, target, seed=RANDOM_SEED)

    for d in (TABLES, FIGURES, MODELS):
        d.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLES / f"model_comparison_{tag}.csv", index=False)
    cv.to_csv(TABLES / f"cv_folds_{tag}.csv", index=False)
    holdout.to_csv(TABLES / f"holdout_predictions_{tag}.csv")
    for name, model in fitted.items():
        joblib.dump(model, MODELS / f"{tag}_{name}.joblib")

    best = summary.loc[summary.model != "baseline_mean", "model"].iloc[0]
    plot_cv_rmse(cv, list(summary.model), f"{tag}: nested CV error by model", FIGURES / f"cv_rmse_{tag}.png")
    plot_actual_vs_predicted(holdout, target, best, f"{tag}: holdout players, {best}", FIGURES / f"actual_vs_pred_{tag}.png")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare models on a player-level feature table.")
    parser.add_argument("--tag", choices=POSITIONS, nargs="+", default=list(POSITIONS))
    parser.add_argument("--target", default=None, help="Defaults to TARGETS[tag] in src/config.py")
    parser.add_argument("--features", nargs="+", default=MODEL_FEATURES)
    parser.add_argument("--input", default=None, help="Parquet file; defaults to data/processed/player_features_<tag>.parquet")
    args = parser.parse_args()

    cols = ["model", "cv_rmse_mean", "cv_rmse_std", "test_rmse", "cv_spearman_mean", "test_spearman", "cv_rmse_vs_baseline_pct"]
    for tag in args.tag:
        path = args.input or DATA_PROCESSED / f"player_features_{tag}.parquet"
        summary = run(path, args.target or TARGETS[tag], args.features, tag)
        print(f"== {tag}")
        print(summary[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
