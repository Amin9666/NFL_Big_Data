"""Clean raw competition files into parquet tables and log every row removed."""
import pandas as pd

from src.config import DATA_PROCESSED, MAX_ACCEL, MAX_SPEED, RAW_FILES, TABLES

QUALITY_LOG: list[dict] = []


def log_step(table: str, step: str, before: int, after: int) -> None:
    QUALITY_LOG.append({"table": table, "step": step, "rows_before": before, "rows_removed": before - after, "rows_after": after})


def drop_with_log(df: pd.DataFrame, mask_keep, table: str, step: str) -> pd.DataFrame:
    out = df[mask_keep]
    log_step(table, step, len(df), len(out))
    return out


def clean_tracking(df: pd.DataFrame, table: str, keys: list[str]) -> pd.DataFrame:
    df = drop_with_log(df, df[["x", "y", "s", "a"]].notna().all(axis=1), table, "missing x/y/s/a")
    df = drop_with_log(df, ~df.duplicated(keys + ["time"]), table, "duplicate frames")
    df = drop_with_log(df, (df.s <= MAX_SPEED) & (df.a <= MAX_ACCEL), table, f"speed > {MAX_SPEED} yd/s or accel > {MAX_ACCEL} yd/s^2")
    return df.sort_values(keys + ["time"]).reset_index(drop=True)


def prepare_combine() -> pd.DataFrame:
    df = pd.read_csv(RAW_FILES / "combine_tracking.csv", parse_dates=["time"])
    log_step("combine_tracking", "raw", len(df), len(df))
    df = drop_with_log(df, df.entity_type == "PLAYER", "combine_tracking", "ball rows (entity_type != PLAYER)")
    return clean_tracking(df.drop(columns="entity_type"), "combine_tracking", ["nfl_id", "event_id", "drill_name", "attempt"])


def prepare_plays(games: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_csv(RAW_FILES / "player_play.csv")
    log_step("player_play", "raw", len(df), len(df))
    df = df.merge(games[["game_id", "season", "season_type"]], on="game_id", how="left")
    df = drop_with_log(df, df.season_type == "REG", "player_play", "non-regular-season games")
    df = drop_with_log(df, df.play_nullified_by_penalty != "Y", "player_play", "plays nullified by penalty")
    return drop_with_log(df, ~df.duplicated(["game_id", "play_id", "nfl_id"]), "player_play", "duplicate player-plays")


def prepare_game_tracking(plays: pd.DataFrame) -> pd.DataFrame:
    cols = ["game_id", "play_id", "nfl_id", "time", "x", "y", "s", "a", "dir", "event"]
    keep = plays[["game_id", "play_id", "nfl_id"]]
    parts = []
    for season in (2023, 2024, 2025):
        raw = pd.read_csv(RAW_FILES / f"game_tracking_{season}.csv", usecols=cols, parse_dates=["time"], engine="pyarrow")
        log_step("game_tracking", f"raw {season}", len(raw), len(raw))
        parts.append(raw.merge(keep, on=["game_id", "play_id", "nfl_id"], how="inner"))
        log_step("game_tracking", f"{season}: frames not in kept regular-season player-plays", len(raw), len(parts[-1]))
    df = pd.concat(parts, ignore_index=True)
    for c in ("x", "y", "s", "a", "dir"):
        df[c] = df[c].astype("float32")
    return clean_tracking(df, "game_tracking", ["game_id", "play_id", "nfl_id"])


def main() -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    games = pd.read_csv(RAW_FILES / "games.csv")
    players = pd.read_csv(RAW_FILES / "players.csv")
    log_step("players", "raw", len(players), len(players))
    players = drop_with_log(players, ~players.nfl_id.duplicated(), "players", "duplicate nfl_id")

    players.to_parquet(DATA_PROCESSED / "players.parquet", index=False)
    games.to_parquet(DATA_PROCESSED / "games.parquet", index=False)
    pd.read_csv(RAW_FILES / "combine_results.csv").to_parquet(DATA_PROCESSED / "combine_results.parquet", index=False)
    prepare_combine().to_parquet(DATA_PROCESSED / "combine_tracking.parquet", index=False)
    plays = prepare_plays(games)
    plays.to_parquet(DATA_PROCESSED / "player_play.parquet", index=False)
    prepare_game_tracking(plays).to_parquet(DATA_PROCESSED / "game_tracking.parquet", index=False)

    log = pd.DataFrame(QUALITY_LOG)
    log.to_csv(TABLES / "data_cleaning_log.csv", index=False)
    print(log.to_string(index=False))


if __name__ == "__main__":
    main()
