"""Day 13 data: nflverse play-by-play 2019-2025, fourth downs only (plus the go/punt/kick outcome columns)."""
import io
from pathlib import Path
import pandas as pd
import requests
OUT = Path(__file__).parent / "data"; OUT.mkdir(exist_ok=True)
cols = ["game_id", "season", "week", "season_type", "posteam", "defteam", "home_team", "qtr", "game_seconds_remaining",
        "half_seconds_remaining", "down", "ydstogo", "yardline_100", "score_differential", "posteam_timeouts_remaining",
        "defteam_timeouts_remaining", "play_type", "fourth_down_converted", "fourth_down_failed", "wp", "wpa", "ep", "epa",
        "spread_line", "total_line", "roof", "surface", "temp", "wind", "posteam_type", "result", "desc"]
parts = []
for yr in range(2019, 2026):
    url = f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{yr}.csv.gz"
    r = requests.get(url, timeout=300); r.raise_for_status()
    df = pd.read_csv(io.BytesIO(r.content), compression="gzip", low_memory=False, usecols=lambda c: c in cols)
    parts.append(df[df.down == 4]); print(yr, len(parts[-1]), flush=True)
pd.concat(parts).to_csv(OUT / "fourth_downs_2019_2025.csv.gz", index=False)
print("NFL done")
