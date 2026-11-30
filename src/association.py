"""First test (build plan Phase 2): does the movement score correlate with the game outcome?"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.config import DATA_PROCESSED, POSITIONS, RANDOM_SEED, TABLES, TARGETS

N_BOOT = 5000


def bootstrap_ci(x: np.ndarray, y: np.ndarray, stat, seed: int = RANDOM_SEED, n_boot: int = N_BOOT):
    rng = np.random.default_rng(seed)
    n = len(x)
    draws = [stat(x[i], y[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    return np.nanpercentile(draws, [2.5, 97.5])


def association(df: pd.DataFrame, predictor: str, target: str) -> dict:
    d = df[[predictor, target]].dropna()
    x, y = d[predictor].to_numpy(), d[target].to_numpy()
    r, p = pearsonr(x, y)
    rho = spearmanr(x, y).statistic
    slope = np.polyfit(x, y, 1)[0]
    r_lo, r_hi = bootstrap_ci(x, y, lambda a, b: pearsonr(a, b)[0])
    rho_lo, rho_hi = bootstrap_ci(x, y, lambda a, b: spearmanr(a, b).statistic)
    return {"predictor": predictor, "target": target, "n": len(d), "pearson_r": r, "r_ci_low": r_lo, "r_ci_high": r_hi,
            "p_value": p, "spearman": rho, "rho_ci_low": rho_lo, "rho_ci_high": rho_hi, "slope_per_sd": slope}


PREDICTORS = ["movement_score", "z_top_speed", "z_peak_accel", "z_peak_decel", "z_cut_speed_retention",
              "z_cut_recovery_time", "forty", "short_shuttle", "three_cone", "draft_overall_pick"]


def main() -> None:
    rows = []
    for pos in POSITIONS:
        df = pd.read_parquet(DATA_PROCESSED / f"player_features_{pos}.parquet")
        for pred in PREDICTORS:
            if df[pred].notna().sum() >= 8:
                rows.append({"position": pos, **association(df, pred, TARGETS[pos])})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "association_tests.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
