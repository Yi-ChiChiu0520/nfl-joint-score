# Roster-Aware Joint Score Modeling for NFL Games

CSCI 467 final project (Ethan Chiu). Before kickoff, predict a bivariate normal over
(home points, away points) and read P(home win), P(home covers), P(over) off it.

## Setup

Needs Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce the midterm report

```bash
./run_all.sh                       # ~7 min on CPU; or run the steps below one by one
```

| Step | Command | Output | Report section |
|---|---|---|---|
| 1 | `python scripts/01_download.py` | `data/raw/` (nflverse schedules + per-team-game EPA) | 3 |
| 2 | `python scripts/02_features.py` | `data/processed/games_alpha{0.1,0.15,0.25}.parquet` | 3 |
| – | `python -m pytest tests` | leakage unit test | 3 |
| 3 | `python scripts/03_sweep.py` | `results/sweep.csv` (81 MLP + 36 linear dev runs) | 4 |
| 4 | `python scripts/04_evaluate.py` | `results/results.json`, `results/tables.md` | 5 |
| 5 | `python scripts/05_error_analysis.py` | `results/error_sample.csv` (40 random dev mistakes) | 6 |

`results/tables.md` has every table and number in the report.

## Weekly predictions

```bash
python scripts/06_predict.py --week 9 --refresh   # pull latest scores/lines/QBs (~15 s), then predict
python scripts/06_predict.py --week 8             # use data already on disk
python scripts/06_predict.py --season 2025 --week 3
```

This prints one row per game: the pick, P(home win), predicted home margin and total, the Vegas spread and total, ATS and O/U picks, and, for finished games, the final score and whether each pick was right. It also saves `results/predictions_<season>_wk<week>.csv`.

- It uses the same model as the report (seed 0, trained on 2006–2020).
- For upcoming games, the Vegas line is the current line, not the closing line, so it can still move. Games more than about a week out have no line or listed QBs yet; those columns stay blank until a later `--refresh`.

## Code layout

```
nflmodel/
  data.py       download nflverse, aggregate play-by-play to team-game EPA / success rate
  features.py   leak-free EWMA team stats, Elo, QB-change flag (one row per game)
  models.py     feature lists, splits, metrics, baselines, bivariate-normal MLP
scripts/        numbered pipeline steps
tests/          leakage test: dropping future games must not change any feature
```

Key design points:
- **No leakage:** `build_features` writes each game's row *before* updating team state with that game's result.
- **Splits by season:** train 2006–2020, dev 2021–2022, test 2023–2025, forward test = played 2026 games.
- **Lines are not inputs:** `spread_line` and `total_line` are only used for the cover / over labels and the Vegas reference.

## Adding features for the final report

1. Compute the new pre-kickoff columns inside the game loop in `nflmodel/features.py` (before the update step), or merge them in by `game_id` afterward. Example: a starting QB's own rolling EPA, injury-report counts, or LLM-extracted text fields.
2. Add the column names to a new group in `nflmodel/models.py` (next to `STATCOLS`, `CTX`, `QB`) and include it in `ALL_FEATURES`.
3. Add the group to `groups` in `scripts/04_evaluate.py` so it shows up in the ablation.
4. Rerun `pytest` to confirm there's still no leakage.

Data source: [nflverse](https://github.com/nflverse/nflverse-data), via `nflreadpy`.
