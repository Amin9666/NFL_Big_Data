import numpy as np
import pandas as pd

from src.modeling import compare_models


def synthetic_players(n=40, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"shuttle": rng.normal(4.2, 0.15, n), "cone": rng.normal(6.9, 0.2, n), "top_speed": rng.normal(21, 0.8, n)})
    df["separation"] = 3 - 2 * (df.shuttle - 4.2) + 0.3 * (df.top_speed - 21) + rng.normal(0, 0.2, n)
    return df


def test_compare_models_outputs_and_signal():
    df = synthetic_players()
    summary, cv, fitted, holdout = compare_models(df, ["shuttle", "cone", "top_speed"], "separation", n_repeats=2)

    assert set(summary.model) == {"baseline_mean", "linear", "ridge", "random_forest", "gradient_boosting"}
    assert len(holdout) == 8
    assert len(cv) == 5 * 5 * 2
    linear = summary.set_index("model").loc["linear"]
    baseline = summary.set_index("model").loc["baseline_mean"]
    assert linear.cv_rmse_mean < baseline.cv_rmse_mean
    assert linear.cv_rmse_vs_baseline_pct > 0


def test_reproducible_with_fixed_seed():
    df = synthetic_players()
    a, *_ = compare_models(df, ["shuttle", "cone", "top_speed"], "separation", n_repeats=1)
    b, *_ = compare_models(df, ["shuttle", "cone", "top_speed"], "separation", n_repeats=1)
    cols = ["cv_rmse_mean", "test_rmse"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
