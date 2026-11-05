"""Download nflverse schedules and play-by-play, aggregate to one row per team per game."""
import nflreadpy as nfl
import polars as pl
from .paths import RAW

PBP_COLS = ["game_id", "season", "posteam", "defteam", "epa", "success", "pass", "rush"]


def download(first_season=2005, last_season=2026):
    sched = nfl.load_schedules().filter(pl.col("season") >= first_season)
    sched.write_parquet(RAW / "schedules.parquet")
    parts = []
    for y in range(first_season, last_season + 1):
        p = nfl.load_pbp([y]).select(PBP_COLS)
        p = p.filter(pl.col("posteam").is_not_null() & pl.col("epa").is_not_null()
                     & ((pl.col("pass") == 1) | (pl.col("rush") == 1)))
        g = p.group_by(["game_id", "season", "posteam", "defteam"]).agg(
            pl.len().alias("plays"),
            pl.col("epa").mean().alias("epa"),
            pl.col("success").mean().alias("sr"),
            pl.col("epa").filter(pl.col("pass") == 1).mean().alias("pass_epa"),
            pl.col("epa").filter(pl.col("rush") == 1).mean().alias("rush_epa"),
        )
        parts.append(g)
        print(f"  {y}: {g.height} team-games", flush=True)
    pl.concat(parts).write_parquet(RAW / "team_games.parquet")
