# Roster-Aware Joint Score Modeling for NFL Games

CSCI 467 final project (Ethan Chiu). Before kickoff, the model predicts the full distribution of an NFL
game's final score (a probability table over home and away points from 0 to 60) and reads
P(home win), P(home covers the spread) and P(over) off that one table.

**Final model:** an MLP with a discrete score head (two softmaxes over 0–60 points), trained on leak-free
team EPA statistics, Elo, game context and a shrunk starting-QB rating, averaged over 5 seeds.

## Data

All data is public [nflverse](https://github.com/nflverse/nflverse-data) data (schedules and closing lines,
play-by-play, injury reports, depth charts), downloaded by `scripts/01_download.py` through
[`nflreadpy`](https://github.com/nflverse/nflreadpy). No data needs to be downloaded by hand.

## Setup

Python 3.11+.

```bash
python3 -m venv .venv && source .venv/bin/activate     # or: conda create -n nfl -c conda-forge python=3.12
pip install -r requirements.txt
```

## Commands that generate every result

```bash
./run_all.sh        # everything below, in order (~15 min on a laptop CPU)
```

| # | Command | Output | Used in |
|---|---|---|---|
| 1 | `python scripts/01_download.py` | `data/raw/*.parquet`: schedules, team-game EPA, QB-game EPA, injuries, starters | all |
| 2 | `python scripts/02_features.py` | `data/processed/games_alpha*.parquet`: leak-free features | all |
| 3 | `python -m pytest -q tests` | leakage test: deleting future games must not change any feature | report §3 |
| 4 | `python scripts/03_sweep.py` | `results/sweep.csv`: midterm MLP dev grid | midterm report |
| 5 | `python scripts/04_evaluate.py` | `results/tables.md`: midterm results | midterm report |
| 6 | `python scripts/05_error_analysis.py` | `results/error_sample.csv`: midterm error sample | midterm report |
| 7 | `python scripts/07_final_sweep.py` | `results/final_sweep.csv`: discrete MLP (48 runs) and LightGBM (18 runs) dev grids (hyperparameter results in §4) | final §4 |
| 8 | `python scripts/08_final_evaluate.py` | `results/final_tables.md`, `results/final_results.json`: Tables 1–4 (splits, main results, ablation, subgroups), bootstrap CIs, calibration check, 2026 forward test | final §3, §5 |
| 9 | `python scripts/09_final_error_analysis.py` | `results/final_error_sample.csv`: 40 random dev mistakes, error statistics and Table 5 (example games) | final §6 |
| 10 | `python scripts/10_figures.py` | `results/figures/*.pdf`: Figures 1–2 | final §5 |

`results/final_tables.md` has the numbers in the final report's Tables 1–4 and Section 5; step 9 prints the
error-analysis numbers and Table 5 (Section 6). Results are deterministic (fixed seeds)
on a given machine. nflverse occasionally revises play-by-play data, and the 2026 forward test grows each
week, so re-downloading later can shift numbers slightly.

## Weekly predictions

```bash
python scripts/06_predict.py --week 14 --refresh          # pull latest scores/lines/QBs/injuries, then predict
python scripts/06_predict.py --season 2025 --week 3       # any past week (graded against the final score)
python scripts/06_predict.py --week 14 --model midterm    # the midterm bivariate-normal MLP instead
```

## Code layout

```
nflmodel/
  data.py          download nflverse data and reduce it to small tables
  features.py      leak-free features: EWMA team stats, Elo, QB rating, injury counts, season context
  models.py        feature groups, splits, metrics, baselines, midterm bivariate-normal MLP
  final_models.py  discrete score head MLP, seed ensemble, Platt calibration, LightGBM baseline
scripts/           numbered pipeline steps (table above)
tests/             leakage test
```

Key design points:
- **No leakage:** each game's features are written before that game's result updates any state. Injury
  reports and depth charts are pre-game publications.
- **Splits by season:** train 2006–2020, dev 2021–2022, test 2023–2025, forward test = played 2026 games.
- **Selection on dev only:** hyperparameters, the final feature set (dev ablation) and the decision not to
  calibrate were all chosen on dev; the test set was evaluated once.
- **Betting lines are never inputs;** they only define the cover/over labels and the Vegas reference.
