"""Join Combine movement features to regular-season outcomes: one table per position."""
import pandas as pd

from src.combine_features import all_run_metrics, player_movement_features
from src.config import (
    CB_MAX_GAP_AT_BREAK, DATA_PROCESSED, MIN_CB_PLAYS, MIN_PLAYS, POSITIONS, SMOOTH_WINDOW, TABLES,
)
from src.game_outcomes import cb_trail, cb_trail_plays, wr_separation

DRILL_TYPES = ["FORTY_YARD_DASH", "SKILL_DRILLS_WR", "SKILL_DRILLS_DB"]
CONTEXT_COLS = ["nfl_id", "display_name", "draft_year", "draft_overall_pick"]
STOPWATCH_COLS = ["nfl_id", "forty", "ten_yd_split", "short_shuttle", "three_cone", "combine_weight"]


def load_inputs():
    players = pd.read_parquet(DATA_PROCESSED / "players.parquet")
    combine = pd.read_parquet(DATA_PROCESSED / "combine_tracking.parquet")
    ids = players.loc[players.nfl_position.isin(POSITIONS), "nfl_id"]
    combine = combine[combine.nfl_id.isin(ids) & combine.drill_type.isin(DRILL_TYPES)]
    plays = pd.read_parquet(DATA_PROCESSED / "player_play.parquet")
    stopwatch = pd.read_parquet(DATA_PROCESSED / "combine_results.parquet")[STOPWATCH_COLS]
    return players, combine, plays, stopwatch


def cb_outcomes(plays, players, cache=True):
    path = DATA_PROCESSED / "cb_trail_plays.parquet"
    if cache and path.exists():
        trail_plays = pd.read_parquet(path)
    else:
        tracking = pd.read_parquet(DATA_PROCESSED / "game_tracking.parquet")
        trail_plays = cb_trail_plays(plays, tracking, players)
        trail_plays.to_parquet(path, index=False)
    in_phase = trail_plays[trail_plays.gap_at_break <= CB_MAX_GAP_AT_BREAK]
    return cb_trail(in_phase, plays), len(trail_plays), len(in_phase)


def build(runs, players, plays, stopwatch, outcomes, position, min_plays):
    movement = player_movement_features(runs, players, position)
    df = movement.merge(outcomes[position], on="nfl_id", how="inner")
    linked = len(df)
    df = df[df.n_plays >= min_plays]
    df = df.merge(players[CONTEXT_COLS], on="nfl_id").merge(stopwatch, on="nfl_id", how="left")
    return df, linked


def main(window: int = SMOOTH_WINDOW) -> None:
    players, combine, plays, stopwatch = load_inputs()
    runs = all_run_metrics(combine, window)
    runs.to_parquet(DATA_PROCESSED / "combine_runs.parquet", index=False)

    cb, n_pairs, n_in_phase = cb_outcomes(plays, players)
    outcomes = {"WR": wr_separation(plays, players), "CB": cb}
    min_plays = {"WR": MIN_PLAYS, "CB": MIN_CB_PLAYS}

    log = [{"position": "CB", "step": "man-coverage plays matched to a tracked receiver", "count": n_pairs},
           {"position": "CB", "step": f"kept: gap at break <= {CB_MAX_GAP_AT_BREAK} yd", "count": n_in_phase}]
    for pos in POSITIONS:
        n_pos = int((players.nfl_position == pos).sum())
        df, linked = build(runs, players, plays, stopwatch, outcomes, pos, min_plays[pos])
        df.to_parquet(DATA_PROCESSED / f"player_features_{pos}.parquet", index=False)
        log += [{"position": pos, "step": "players at position", "count": n_pos},
                {"position": pos, "step": "with Combine tracking and a game outcome", "count": linked},
                {"position": pos, "step": f"final sample (>= {min_plays[pos]} plays)", "count": len(df)}]
    log = pd.DataFrame(log)
    log.to_csv(TABLES / "sample_linkage.csv", index=False)
    print(log.to_string(index=False))


if __name__ == "__main__":
    main()
