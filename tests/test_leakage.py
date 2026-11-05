"""Features of a game must not change when later games are removed."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from nflmodel.features import build_features


def test_no_future_leakage():
    full = build_features(0.15, save=False).set_index("game_id")
    cut = build_features(0.15, cutoff="2016-11-13", save=False).set_index("game_id")
    cols = [c for c in cut.columns if c.startswith(("h_", "a_"))] + ["elo_diff"]
    num = full.loc[cut.index, cols].select_dtypes("number").columns
    diff = (full.loc[cut.index, num] - cut[num]).abs().max().max()
    assert len(cut) > 3000
    assert diff == 0.0, f"features changed by {diff} when future games were removed"
