"""Phase 3: is the CB result driven by who the CB covers and how he aligns?

Play-level trail gain is regressed on receiver quality and alignment; the per-CB mean
residual is an adjusted outcome that is then re-tested against the movement score.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.association import association
from src.build_features import cb_outcomes
from src.config import CB_MAX_GAP_AT_BREAK, DATA_PROCESSED, MIN_CB_PLAYS, TABLES
from src.game_outcomes import route_separation

CONFOUNDERS = ["receiver_sep_oe", "receiver_pick", "gap_at_snap", "gap_at_break"]


def play_table(plays: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    trail = pd.read_parquet(DATA_PROCESSED / "cb_trail_plays.parquet")
    trail = trail[trail.gap_at_break <= CB_MAX_GAP_AT_BREAK]
    quality = route_separation(plays).groupby("nfl_id").sep_over_expected.mean()
    pick = players.set_index("nfl_id").draft_overall_pick
    trail["receiver_sep_oe"] = trail.receiver_id.map(quality)
    # Undrafted receivers get a pick after the last drafted slot.
    trail["receiver_pick"] = trail.receiver_id.map(pick).fillna(pick.max() + 1)
    return trail.dropna(subset=CONFOUNDERS)


def adjusted_outcome(trail: pd.DataFrame) -> tuple[pd.DataFrame, object]:
    fit = smf.ols("trail_gain ~ " + " + ".join(CONFOUNDERS), data=trail).fit(cov_type="cluster", cov_kwds={"groups": trail.nfl_id})
    trail = trail.assign(trail_gain_adj=fit.resid)
    per_cb = trail.groupby("nfl_id").agg(
        n_plays=("play_id", "size"),
        trail_gain=("trail_gain", "mean"),
        trail_gain_adj=("trail_gain_adj", "mean"),
        **{f"mean_{c}": (c, "mean") for c in CONFOUNDERS},
    ).reset_index()
    return per_cb, fit


def main() -> None:
    plays = pd.read_parquet(DATA_PROCESSED / "player_play.parquet")
    players = pd.read_parquet(DATA_PROCESSED / "players.parquet")
    features = pd.read_parquet(DATA_PROCESSED / "player_features_CB.parquet")[["nfl_id", "movement_score"]]

    trail = play_table(plays, players)
    per_cb, fit = adjusted_outcome(trail)
    df = features.merge(per_cb[per_cb.n_plays >= MIN_CB_PLAYS], on="nfl_id")

    rows = [association(df, "movement_score", "trail_gain"), association(df, "movement_score", "trail_gain_adj")]
    rows += [association(df, "movement_score", f"mean_{c}") for c in CONFOUNDERS]
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "cb_confounding.csv", index=False)

    coefs = pd.DataFrame({"coef": fit.params, "ci_low": fit.conf_int()[0], "ci_high": fit.conf_int()[1], "p_value": fit.pvalues})
    coefs.to_csv(TABLES / "cb_trail_play_model.csv")
    print(f"play-level model: n={int(fit.nobs)} plays, R^2={fit.rsquared:.3f}")
    print(coefs.round(3).to_string())
    print(out[["predictor", "target", "n", "pearson_r", "r_ci_low", "r_ci_high", "p_value"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
