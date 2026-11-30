"""Phase 3 robustness: smoothing window, minimum-play threshold, and leave-one-component-out."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.association import association
from src.build_features import cb_outcomes, load_inputs
from src.combine_features import SCORE_COMPONENTS, all_run_metrics, player_movement_features
from src.config import DATA_PROCESSED, FIGURES, MIN_CB_PLAYS, MIN_PLAYS, POSITIONS, SMOOTH_WINDOW, TABLES, TARGETS
from src.game_outcomes import wr_separation

WINDOWS = [3, 5, 7, 9]
MIN_PLAYS_GRID = {"WR": [25, 50, 100, 200], "CB": [5, 10, 15, 20]}
DEFAULT_MIN = {"WR": MIN_PLAYS, "CB": MIN_CB_PLAYS}
COLORS = {"WR": "#0072B2", "CB": "#D55E00"}


def joined(movement: pd.DataFrame, outcome: pd.DataFrame, min_plays: int) -> pd.DataFrame:
    df = movement.merge(outcome, on="nfl_id")
    return df[df.n_plays >= min_plays]


def run_checks() -> pd.DataFrame:
    players, combine, plays, _ = load_inputs()
    outcomes = {"WR": wr_separation(plays, players), "CB": cb_outcomes(plays, players)[0]}
    rows = []

    for window in WINDOWS:
        runs = all_run_metrics(combine, window)
        for pos in POSITIONS:
            df = joined(player_movement_features(runs, players, pos), outcomes[pos], DEFAULT_MIN[pos])
            rows.append({"check": "smoothing window (frames)", "setting": window, "position": pos,
                         **association(df, "movement_score", TARGETS[pos])})

    runs = pd.read_parquet(DATA_PROCESSED / "combine_runs.parquet") if (DATA_PROCESSED / "combine_runs.parquet").exists() else all_run_metrics(combine, SMOOTH_WINDOW)
    for pos in POSITIONS:
        movement = player_movement_features(runs, players, pos)
        for m in MIN_PLAYS_GRID[pos]:
            df = joined(movement, outcomes[pos], m)
            rows.append({"check": "minimum plays", "setting": m, "position": pos, **association(df, "movement_score", TARGETS[pos])})

        df = joined(movement, outcomes[pos], DEFAULT_MIN[pos])
        for left_out in SCORE_COMPONENTS:
            kept = {c: s for c, s in SCORE_COMPONENTS.items() if c != left_out}
            df = df.assign(score_loo=pd.DataFrame({c: s * df[f"z_{c}"] for c, s in kept.items()}).mean(axis=1))
            rows.append({"check": "leave one component out", "setting": left_out, "position": pos,
                         **association(df, "score_loo", TARGETS[pos])})
    return pd.DataFrame(rows)


def plot(results: pd.DataFrame, path) -> None:
    checks = list(results.check.unique())
    fig, axes = plt.subplots(1, len(checks), figsize=(13, 4.2), sharey=True)
    for ax, check in zip(axes, checks):
        sub = results[results.check == check].assign(setting=lambda d: d.setting.astype(str))
        for i, pos in enumerate(POSITIONS):
            s = sub[sub.position == pos].reset_index(drop=True)
            xpos = s.index + (i - 0.5) * 0.25
            ax.errorbar(xpos, s.pearson_r, yerr=[s.pearson_r - s.r_ci_low, s.r_ci_high - s.pearson_r],
                        fmt="o", color=COLORS[pos], capsize=3, label=pos)
            if check == "minimum plays":
                ax.set_xticks(range(len(s)))
                ax.set_xticklabels(["WR/CB\n" + "/".join(str(MIN_PLAYS_GRID[p][j]) for p in POSITIONS) for j in range(len(s))])
            else:
                ax.set_xticks(range(len(s)))
                ax.set_xticklabels([x.replace("cut_", "").replace("_", " ") for x in s.setting], rotation=30, ha="right")
        ax.axhline(0, color="#000000", linewidth=0.8)
        ax.set_title(check)
    axes[0].set_ylabel("Pearson r: movement score vs outcome\n(95% bootstrap CI)")
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("WR: near zero at every setting.  CB: estimate swings with the minimum-play threshold, so it is not robust")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    results = run_checks()
    results.to_csv(TABLES / "sensitivity.csv", index=False)
    plot(results, FIGURES / "sensitivity.png")
    print(results[["check", "setting", "position", "n", "pearson_r", "r_ci_low", "r_ci_high"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
