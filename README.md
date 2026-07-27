# 3-Elo Hybrid Rating System for International Football

A Python tool to compute dynamic **3-Elo Hybrid ratings** (Overall, Offensive, and Defensive Elo) for international football match datasets.

## Overview

The 3-Elo Hybrid model decouples traditional scalar Elo into three specialized rating dimensions:
1. **Overall Elo ($R_E$)**: Predicts match win/draw/loss outcomes via a logistic win expectancy model.
2. **Offensive Elo ($R_O$)**: Measures a team's goal-scoring potency.
3. **Defensive Elo ($R_D$)**: Measures a team's goal-concession prevention capability.

This implementation uses the **optimal Model $M_{14}$ parameters** calibrated via Optuna on historical international match data under the Fast Horizon standard loss.

## Model Parameters

| Parameter | Symbol | Optimal Value | Description |
| :--- | :--- | :--- | :--- |
| `K_base` | $K_{\text{base}}$ | `24.0078` | Base K-factor step size |
| `M_overall` | $M_{\text{overall}}$ | `1.9190` | Competitive match multiplier for Overall Elo |
| `H_overall` | $H_{\text{overall}}$ | `288.3705` | Home advantage rating points for Overall Elo |
| `divisor_overall` | $\text{divisor}_{\text{overall}}$ | `391.7706` | Logistic scale divisor for Overall Elo |
| `M_style` | $M_{\text{style}}$ | `1.0745` | Competitive match multiplier for Style (Off/Def) Elo |
| `H_style` | $H_{\text{style}}$ | `64.0905` | Home advantage rating points for Style Elo |
| `divisor_style` | $\text{divisor}_{\text{style}}$ | `1380.4295` | Goal expectation scale divisor for Style Elo |
| `K_scale` | $K_{\text{scale}}$ | `1.0471` | Scaling factor for Offensive/Defensive K-factors |

## Requirements & Installation

- Python 3.8+
- `pandas`
- `numpy`
- `kagglehub` (optional, for automatic Kaggle dataset downloading)

Install dependencies:
```bash
pip install pandas numpy kagglehub
```

## Usage

### 1. Default Mode
If no command-line arguments are provided, the script reads from `./data/results.csv` by default and saves the calculated ratings dataset to `data/results_3elo.csv`. If no dataset is found in `./data/`, it attempts to download the latest international football match dataset from Kaggle (`martj42/international-football-results-from-1872-to-2017`):

```bash
python compute_3elo.py
# Output generated: data/results_3elo.csv
```

### 2. Custom Input File
Pass a custom match CSV file as the first parameter. The output file will automatically be saved to the `data/` folder with `_3elo` appended to the filename stem:

```bash
python compute_3elo.py my_matches.csv
# Output generated: data/my_matches_3elo.csv
```

### 3. Custom Input & Output Files
Specify both the input and output file paths explicitly:

```bash
python compute_3elo.py my_matches.csv custom_output.csv
```

## Input Data Requirements

The input CSV file must contain the following columns:
- `date`: Match date (`YYYY-MM-DD`).
- `home_team`: Name of home team.
- `away_team`: Name of away team.
- `home_score`: Home team goals.
- `away_score`: Away team goals.
- `tournament`: Tournament name (matches with `Friendly` use base K-factor; competitive matches apply competitive multipliers $M$).
- `neutral`: `0` for home venue, `1` for neutral venue.

## Output Schema

The output CSV appends 12 new columns to the input dataset:
- `pre_elo_home`, `pre_elo_away`: Pre-match Overall Elo ratings ($R_E$).
- `pre_elo_off_home`, `pre_elo_off_away`: Pre-match Offensive Elo ratings ($R_O$).
- `pre_elo_def_home`, `pre_elo_def_away`: Pre-match Defensive Elo ratings ($R_D$).
- `post_elo_home`, `post_elo_away`: Post-match Overall Elo ratings ($R_E$).
- `post_elo_off_home`, `post_elo_off_away`: Post-match Offensive Elo ratings ($R_O$).
- `post_elo_def_home`, `post_elo_def_away`: Post-match Defensive Elo ratings ($R_D$).

## License

Copyright (C) 2026 César Rennó-Costa.

This project is licensed under the **GNU General Public License v3.0 (GPLv3)**. See the script header or [GNU GPLv3](https://www.gnu.org/licenses/gpl-3.0.html) for full details.
