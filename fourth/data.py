"""Fourth downs -> the decision a coach made (go for it = 1; punt or field goal = 0) and pre-snap features."""
import numpy as np
import pandas as pd

FEATURES = ["ydstogo", "yardline_100", "score_differential", "game_seconds_remaining", "half_seconds_remaining", "qtr",
            "wp", "posteam_timeouts_remaining", "is_home", "spread_for_offense", "season"]
LEAKY = ["wpa", "epa"]          # measured after the snap: they know what happened


def load(path) -> pd.DataFrame:
    d = pd.read_csv(path, low_memory=False)
    d = d[d.play_type.isin(["pass", "run", "punt", "field_goal"]) & d.wp.notna()].copy()
    d["go"] = d.play_type.isin(["pass", "run"]).astype(int)
    d["is_home"] = (d.posteam_type == "home").astype(int)
    d["spread_for_offense"] = np.where(d.is_home == 1, d.spread_line, -d.spread_line)
    d[FEATURES + LEAKY] = d[FEATURES + LEAKY].fillna(0)
    return d.reset_index(drop=True)
