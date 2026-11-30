"""Regular-season outcomes per player.

WR: separation at pass forward, adjusted for route and man/zone coverage.
CB: ground lost to the matched receiver in the 0.5 s after the receiver's break, in man coverage.
"""
import numpy as np
import pandas as pd

from src.config import CB_MATCH_MAX_DIST, CB_MATCH_MAX_LATERAL, CB_TRAIL_DELAY_FRAMES
from src.kinematics import detect_cuts, run_kinematics, turn_angles


def route_separation(plays: pd.DataFrame) -> pd.DataFrame:
    """Route-level separation over expected for every tracked route runner (all positions)."""
    routes = plays[plays.route_ran.notna() & plays.separation_at_pass_forward.notna()].copy()
    cell = ["route_ran", "team_coverage_man_zone"]
    routes["expected_sep"] = routes.groupby(cell, dropna=False).separation_at_pass_forward.transform("mean")
    routes["sep_over_expected"] = routes.separation_at_pass_forward - routes.expected_sep
    return routes


def wr_separation(plays: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    routes = route_separation(plays)
    wr_ids = players.loc[players.nfl_position == "WR", "nfl_id"]
    wr = routes[routes.nfl_id.isin(wr_ids)]
    return wr.groupby("nfl_id").agg(
        n_plays=("play_id", "size"),
        separation=("separation_at_pass_forward", "mean"),
        sep_over_expected=("sep_over_expected", "mean"),
        team=("team_abbr", lambda s: s.mode().iat[0]),
    ).reset_index()


def snap_frame(frames: pd.DataFrame) -> int | None:
    idx = np.flatnonzero(frames.event.to_numpy() == "ball_snap")
    return int(idx[0]) if len(idx) else None


def receiver_break(route: pd.DataFrame, start: int) -> int | None:
    """Frame index (within route) of the receiver's sharpest cut after the snap."""
    seg = route.iloc[start:]
    vx, vy, speed, _ = run_kinematics(seg.x.to_numpy(float), seg.y.to_numpy(float))
    cuts = detect_cuts(speed, turn_angles(vx, vy))
    if not cuts:
        return None
    return start + max(cuts, key=lambda c: c["turn_angle"])["frame"]


def cb_trail_plays(plays: pd.DataFrame, tracking: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """One row per CB man-coverage play where the covered receiver is tracked and identifiable."""
    cb_ids = players.loc[players.nfl_position == "CB", "nfl_id"]
    cb = plays[plays.nfl_id.isin(cb_ids) & (plays.coverage_assignment == "MAN")]
    runners = plays[plays.route_ran.notna()][["game_id", "play_id", "nfl_id", "team_abbr"]]
    pairs = cb[["game_id", "play_id", "nfl_id", "team_abbr"]].merge(runners, on=["game_id", "play_id"], suffixes=("_cb", "_wr"))
    pairs = pairs[pairs.team_abbr_cb != pairs.team_abbr_wr]

    needed = pd.concat([pairs[["game_id", "play_id", "nfl_id_cb"]].set_axis(["game_id", "play_id", "nfl_id"], axis=1),
                        pairs[["game_id", "play_id", "nfl_id_wr"]].set_axis(["game_id", "play_id", "nfl_id"], axis=1)]).drop_duplicates()
    trk = tracking.merge(needed, on=["game_id", "play_id", "nfl_id"])
    by_player_play = {k: g.reset_index(drop=True) for k, g in trk.groupby(["game_id", "play_id", "nfl_id"], sort=False)}

    rows = []
    for (game, play, cb_id), cands in pairs.groupby(["game_id", "play_id", "nfl_id_cb"]):
        cb_trk = by_player_play.get((game, play, cb_id))
        if cb_trk is None or (s := snap_frame(cb_trk)) is None:
            continue
        cb_snap = cb_trk.iloc[s]
        best = None
        for wr_id in cands.nfl_id_wr:
            wr_trk = by_player_play.get((game, play, wr_id))
            if wr_trk is None:
                continue
            at_snap = wr_trk[wr_trk.time == cb_snap.time]
            if at_snap.empty:
                continue
            d = np.hypot(at_snap.x.iat[0] - cb_snap.x, at_snap.y.iat[0] - cb_snap.y)
            if best is None or d < best[1]:
                best = (wr_id, d, abs(at_snap.y.iat[0] - cb_snap.y), wr_trk)
        if best is None or best[1] > CB_MATCH_MAX_DIST or best[2] > CB_MATCH_MAX_LATERAL:
            continue

        wr_id, _, _, wr_trk = best
        joined = wr_trk[["time", "x", "y", "event"]].merge(cb_trk[["time", "x", "y"]], on="time", suffixes=("_wr", "_cb"))
        joined = joined.rename(columns={"x_wr": "x", "y_wr": "y"})
        ws = snap_frame(joined)
        if ws is None:
            continue
        brk = receiver_break(joined, ws)
        if brk is None or brk + CB_TRAIL_DELAY_FRAMES >= len(joined):
            continue
        gap = np.hypot(joined.x - joined.x_cb, joined.y - joined.y_cb).to_numpy()
        rows.append({
            "game_id": game, "play_id": play, "nfl_id": cb_id, "receiver_id": wr_id,
            "gap_at_snap": gap[ws], "gap_at_break": gap[brk],
            "gap_after_break": gap[brk + CB_TRAIL_DELAY_FRAMES],
            "trail_gain": gap[brk + CB_TRAIL_DELAY_FRAMES] - gap[brk],
        })
    return pd.DataFrame(rows)


def cb_trail(trail_plays: pd.DataFrame, plays: pd.DataFrame) -> pd.DataFrame:
    team = plays.groupby("nfl_id").team_abbr.agg(lambda s: s.mode().iat[0])
    out = trail_plays.groupby("nfl_id").agg(
        n_plays=("play_id", "size"),
        gap_after_break=("gap_after_break", "mean"),
        trail_gain=("trail_gain", "mean"),
    ).reset_index()
    out["team"] = out.nfl_id.map(team)
    return out
