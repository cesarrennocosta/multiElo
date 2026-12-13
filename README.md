# Optimized Elo Ratings for International Football (`1EloCac` + $M_{25}$)

A standalone Python implementation for computing optimized **one-dimensional international football Elo ratings (`1EloCac`)** and forecasting exact match scoreline probabilities via a parsimonious **Linear Bivariate Dixon--Coles GLM ($M_{25}$)** across the complete international match history (1872--2026).

> **Note:** The repository also retains the legacy multi-dimensional **3-Elo Hybrid** calculator (`compute_3elo.py`) for backward compatibility (see [Legacy 3-Elo Hybrid](#legacy-multi-dimensional-3-elo-hybrid) below).

---

## Overview: The `1EloCac` Reference Rating System

`1EloCac` preserves the strict single-scalar linear ordering required for official rankings and tournament seeding while addressing the key structural limitations of standard Elo implementations:

1. **Five Monotonic Competition-Tier Weights ($K_{\text{tier}}$):** Strictly ordered update weights from international friendlies up to FIFA World Cup finals ($K_{\text{friendly}} \le K_{\text{minor}} \le K_{\text{qual}} \le K_{\text{major}} < K_{\text{WC}}$).
2. **Goal-Difference Margin Scaling Capped at $C = 6$ Goals:** Rewards decisive victories through a non-linear multiplier $G(N_{\text{eff}})$ using $N_{\text{eff}} = \min(\lvert g_H - g_A \rvert, 6)$, preventing extreme blowout distortion while improving out-of-sample calibration.
3. **Strictly Causal Annual Adaptive Home Advantage ($H_y$):** Instead of assuming a constant home advantage or fitting a retrospective time trend, $H_y$ is updated once at the end of each calendar year $y$ from the **annual mean** net Elo change of home teams across all non-neutral fixtures played in year $y$:

$$H_{y+1} = \max\left(0,\; H_y + K_H \cdot \frac{1}{\lvert \mathcal{M}_y^{\text{home}} \rvert} \sum_{m \in \mathcal{M}_y^{\text{home}}} \Delta R_{\text{home}, m}\right), \qquad H_0 = 100.$$

   This rule requires no look-ahead information, avoids intra-year match-ordering dependencies, stays scale-invariant as annual match volume grows across eras, and extrapolates naturally beyond 2026 with only 10 free rating parameters.
4. **Parsimonious Scoreline Forecasting ($M_{25}$):** Maps scalar rating differentials $\Delta r / 400$ and a neutral-venue indicator into full bivariate Poisson scoreline probability matrices with Dixon--Coles low-score dependence ($\rho$).

---

## Optimal Parameters

Calibrated across 12 independent cold-start Optuna seeds (2,400 total evaluations on the balanced 1950--2026 4-CV validation pool, Winning Seed 111; Fold 4 strictly unseen).

### `1EloCac` Rating Parameters (10 Free Parameters)

| Parameter | Symbol | Optimal Value | Description |
| :--- | :--- | :---: | :--- |
| `K_friendly` | $K_{\text{friendly}}$ | `39.4252` | International friendly matches |
| `K_minor` | $K_{\text{minor}}$ | `39.4351` | Minor regional and invitational tournaments |
| `K_qual` | $K_{\text{qual}}$ | `42.1598` | FIFA World Cup and continental qualifiers |
| `K_major` | $K_{\text{major}}$ | `42.7264` | Major continental championship finals |
| `K_WC` | $K_{\text{WC}}$ | `45.3312` | FIFA World Cup tournament finals |
| `H_init` | $H_0$ (1872) | `100.0000` | Fixed standardized initial home advantage |
| `K_H` | $K_H$ | `0.1636` | Annual adaptation rate on mean non-neutral $\Delta R_{\text{home}}$ |
| `divisor_overall` | $D$ | `544.6134` | Logistic win-expectancy scale divisor ($10^{-\Delta r / D}$) |
| `G2` | $G_2$ | `1.8863` | Goal-margin multiplier for two-goal victories |
| `a_margin` | $a$ | `0.5631` | Linear scaling intercept for margins $3 \le N \le 6$ |
| `b_margin` | $b$ | `0.9039` | Linear scaling slope for margins $3 \le N \le 6$ |
| `max_margin` | $C$ | `6` goals | Fixed saturation ceiling preventing blowout distortion |

### $M_{25}$ Linear Bivariate Dixon--Coles GLM Parameters (5-CV Full, $N = 10{,}150$)

| Parameter Component | Home ($\lambda_h$) | Away ($\mu_a$) |
| :--- | :---: | :---: |
| Baseline Intercept ($\beta_0$) | `+0.4452` | `-0.0705` |
| Overall Rating Slope ($\beta_{\text{diff}}$ on $\Delta r / 400$) | `+0.4588` | `-0.4949` |
| Neutral Venue Effect ($\beta_{\text{neutral}}$) | `-0.1134` | `+0.3063` |
| Dixon--Coles Low-Score Correlation ($\rho$) | `-0.0461` | *(shared)* |

---

## Requirements & Installation

- Python 3.8+
- `pandas`, `numpy`
- `kagglehub` *(optional, only if auto-downloading the Kaggle dataset)*

```bash
pip install pandas numpy
```

---

## Usage (`compute_1elocac.py`)

### 1. Compute Full Chronological `1EloCac` Ratings & Latest Rankings
Reads `./data/results.csv` by default (or downloads the latest dataset from Kaggle if absent) and generates three output files in `./data/`:

```bash
python compute_1elocac.py
```

Generated files:
- `data/results_1elocac.csv`: Complete chronological match history with `pre_elo_home`, `pre_elo_away`, `elo_diff`, `post_elo_home`, `post_elo_away`, and `home_advantage_H`.
- `data/rankings_1elocac_latest.csv`: Current national-team leaderboard (`rank`, `team`, `rating_1elocac`, `matches_played`, `last_match_date`).
- `data/home_advantage_trajectory_1elocac.csv`: Annual self-adapted home advantage trajectory $H_y$ (`year`, `H_used`, `H_rescaled_D400`, `non_neutral_matches`, `mean_home_delta_R`).

### 2. Forecast a Fixture (`M25` Dixon--Coles Scoreline Predictor)
Predict expected goals, 3-way win/draw/loss probabilities, and the top 5 most likely scorelines using the latest `1EloCac` ratings:

```bash
# Neutral-venue match (e.g., World Cup final)
python compute_1elocac.py --predict "Spain" "Argentina" --neutral

# Home-venue match
python compute_1elocac.py --predict "Brazil" "Germany"
```

### 3. Custom Input/Output Paths or Options
```bash
python compute_1elocac.py my_matches.csv custom_output.csv --cap 6 --adapt-mode mean
```

### 4. Programmatic Python API
```python
import pandas as pd
from compute_1elocac import compute_1elocac_ratings, predict_match_m25

df = pd.read_csv("data/results.csv")
df_rated, df_rankings, df_h_traj = compute_1elocac_ratings(df)

rmap = dict(zip(df_rankings["team"], df_rankings["rating_1elocac"]))
forecast = predict_match_m25(rmap["Spain"], rmap["Argentina"], is_neutral=True)
print(forecast["p_home_win"], forecast["p_draw"], forecast["p_away_win"])
```

---

## Input Data Requirements

The input CSV file must contain:
- `date`: Match date (`YYYY-MM-DD`).
- `home_team`, `away_team`: National team names.
- `home_score`, `away_score`: Full-time goals (unplayed rows with missing scores are skipped automatically).
- `tournament`: Tournament name (mapped into Friendly, Minor, Qualifier, Continental Major, and FIFA World Cup tiers).
- `neutral`: `FALSE`/`0` for home venue, `TRUE`/`1` for neutral venue.

---

## Legacy Multi-Dimensional 3-Elo Hybrid

The earlier exploratory 3-Elo Hybrid calculator (`compute_3elo.py`, separating Overall, Offensive, and Defensive ratings) remains available in the repository:

```bash
python compute_3elo.py
# Output generated: data/results_3elo.csv
```

Both `compute_1elocac.py` and `compute_3elo.py` are executed automatically by the daily GitHub Actions workflow (`.github/workflows/check_kaggle.yml`) whenever the Kaggle international football results dataset is updated.

---

## License

Copyright (C) 2026 César Rennó-Costa.

This project is licensed under the **GNU General Public License v3.0 (GPLv3)**. See [LICENSE](LICENSE) or [GNU GPLv3](https://www.gnu.org/licenses/gpl-3.0.html) for full details.
