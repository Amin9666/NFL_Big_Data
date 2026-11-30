"""Per-run Combine movement metrics, aggregated to one row per player."""
import numpy as np
import pandas as pd

from src.config import SMOOTH_WINDOW
from src.kinematics import detect_cuts, run_kinematics, turn_angles

RUN_KEYS = ["nfl_id", "event_id", "drill_type", "drill_name", "attempt"]
SKILL_DRILL = {"WR": "SKILL_DRILLS_WR", "CB": "SKILL_DRILLS_DB"}
DASH = "FORTY_YARD_DASH"

# Sign makes "higher is better" for every component of the movement score.
SCORE_COMPONENTS = {
    "top_speed": 1,
    "peak_accel": 1,
    "peak_decel": 1,
    "cut_speed_retention": 1,
    "cut_recovery_time": -1,
}


def run_metrics(run: pd.DataFrame, window: int = SMOOTH_WINDOW) -> dict:
    x, y = run.x.to_numpy(float), run.y.to_numpy(float)
    vx, vy, speed, accel = run_kinematics(x, y, window)
    cuts = detect_cuts(speed, turn_angles(vx, vy))
    return {
        "top_speed": speed.max(),
        "vendor_top_speed": run.s.max(),
        "peak_accel": accel.max(),
        "peak_decel": -accel.min(),
        "n_cuts": len(cuts),
        "cut_turn_angle": np.mean([c["turn_angle"] for c in cuts]) if cuts else np.nan,
        "cut_speed_retention": np.mean([c["speed_retention"] for c in cuts]) if cuts else np.nan,
        "cut_recovery_time": np.nanmean([c["recovery_time"] for c in cuts]) if cuts and not all(np.isnan(c["recovery_time"]) for c in cuts) else np.nan,
    }


def all_run_metrics(tracking: pd.DataFrame, window: int = SMOOTH_WINDOW) -> pd.DataFrame:
    rows = [{**dict(zip(RUN_KEYS, key)), **run_metrics(run, window)} for key, run in tracking.groupby(RUN_KEYS, sort=False)]
    return pd.DataFrame(rows)


def zscore_within(df: pd.DataFrame, col: str, by: str) -> pd.Series:
    g = df.groupby(by)[col]
    return (df[col] - g.transform("mean")) / g.transform("std")


def player_movement_features(runs: pd.DataFrame, players: pd.DataFrame, position: str) -> pd.DataFrame:
    """Speed metrics come from the 40; cut metrics from the position's skill drills.

    Each metric is averaged over a player's attempts within a drill, z-scored within the
    drill (drills differ in geometry), then averaged across drills.
    """
    ids = players.loc[players.nfl_position == position, "nfl_id"]
    runs = runs[runs.nfl_id.isin(ids)]
    dash = runs[runs.drill_type == DASH]
    skill = runs[runs.drill_type == SKILL_DRILL[position]]

    speed_cols = ["top_speed", "peak_accel"]
    cut_cols = ["peak_decel", "cut_speed_retention", "cut_recovery_time"]

    per_drill = pd.concat(
        [
            dash.groupby(["nfl_id", "drill_name"])[speed_cols].mean().reset_index(),
            skill.groupby(["nfl_id", "drill_name"])[cut_cols].mean().reset_index(),
        ],
        ignore_index=True,
    )
    for col in speed_cols + cut_cols:
        per_drill[f"z_{col}"] = zscore_within(per_drill, col, "drill_name")

    z_cols = [f"z_{c}" for c in SCORE_COMPONENTS]
    out = per_drill.groupby("nfl_id")[z_cols].mean()
    # Averaging over many drills shrinks spread; re-standardize so components carry equal weight.
    out = (out - out.mean()) / out.std()
    raw = per_drill.groupby("nfl_id")[speed_cols + cut_cols].mean()
    out = raw.join(out)
    out["outlier_flag"] = (out[z_cols].abs() > 3).any(axis=1)
    out["n_skill_drills"] = skill.groupby("nfl_id").drill_name.nunique()
    out["has_dash"] = out.index.isin(dash.nfl_id)

    signed = pd.DataFrame({c: SCORE_COMPONENTS[c] * out[f"z_{c}"] for c in SCORE_COMPONENTS})
    out["movement_score"] = signed.mean(axis=1, skipna=True)
    out["position"] = position
    return out.reset_index()
