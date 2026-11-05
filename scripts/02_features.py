"""Step 2: build features for each EWMA alpha used in the sweep."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from nflmodel.features import build_features

if __name__ == "__main__":
    for a in (0.1, 0.15, 0.25):
        df = build_features(a)
        print(f"alpha={a}: {len(df)} games")
