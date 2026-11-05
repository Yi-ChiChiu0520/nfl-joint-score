"""Step 1: download nflverse data (~2-5 min)."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from nflmodel.data import download

if __name__ == "__main__":
    download()
