# MultiElo: Optimized Scalar (`1EloCac`) and Offensive–Defensive (`2EloODCac`) Elo Ratings for International Football

Standalone Python reference implementations for computing optimized international football Elo ratings and forecasting exact match scoreline distributions via a parsimonious **Linear Bivariate Dixon–Coles GLM ($M_{25}$)** across the complete international match history (1872–2026):

- **`compute_1elocac.py` (`1EloCac` + $M_{25}$):** Regularized **one-dimensional scalar Elo** rating system preserving a single transparent linear ordering for official rankings, tournament seeding, and match simulation (*Optimizing Elo Ratings for International Football*, Rennó-Costa & Csató, 2026).
- **`compute_2eloodcac.py` (`2EloODCac` + $M_{25}$):** Regularized **two-dimensional offensive–defensive Elo** rating system with cross-era Top-10 Consensus Expected Dominance normalization for tactical profiling, historical era analysis, and underdog matchup modeling (*Decoupled Offensive–Defensive Elo Ratings for Tactical Analytics in International Football*, Rennó-Costa & Csató, 2026).
- **`compute_3elo.py` (Legacy 3-Elo Hybrid):** Retained for backward compatibility.

---

## 1. Scalar Reference Model: `1EloCac` + $M_{25}$

`1EloCac` preserves the single-scalar ordering required by governing bodies while optimizing the core components of Elo updates:

1. **Five Monotonic Competition-Tier Weights ($K_{\text{tier}}$):** Ordered from friendlies up to FIFA World Cup finals ($K_{\text{friendly}} \le K_{\text{minor}} \le K_{\text{qual}} \le K_{\text{major}} < K_{\text{WC}}$).
2. **Goal-Difference Margin Scaling Capped at $C = 6$ Goals:** Uses $N_{\text{eff}} = \min(\lvert g_H - g_A \rvert, 6)$ to limit blowout distortion while improving out-of-sample calibration.
3. **Causal Annual Adaptive Home Advantage ($H_y$):** Updated once at the end of each calendar year $y$ from the **annual mean** net Elo change of home teams across non-neutral fixtures:

$$H_{y+1} = \max\left(0,\; H_y + K_H \cdot \frac{1}{\lvert \mathcal{M}_y^{\text{home}} \rvert} \sum_{m \in \mathcal{M}_y^{\text{home}}} \Delta R_{\text{home}, m}\right), \qquad H_0 = 100.$$

4. **Linear Bivariate Dixon–Coles GLM ($M_{25}$):** Maps standardized scalar rating differentials $\Delta r / 400$ and a neutral-venue indicator into full $11 \times 11$ bivariate scoreline probability matrices with low-score correlation $\rho$.

### `1EloCac` Optimal Parameters (12-Seed Optuna Pool, Winning Seed 111)

| Parameter | Symbol | Optimal Value | Description |
| :--- | :--- | :---: | :--- |
| `K_friendly` / `K_minor` | $K_{\text{friendly}}$ / $K_{\text{minor}}$ | `39.4252` / `39.4351` | Friendlies / minor tournaments |
| `K_qual` / `K_major` / `K_WC` | $K_{\text{qual}}$ / $K_{\text{major}}$ / $K_{\text{WC}}$ | `42.1598` / `42.7264` / `45.3312` | Qualifiers / continental / World Cup finals |
| `H_init` / `K_H` | $H_0$ (1872) / $K_H$ | `100.0` (fixed) / `0.1636` | Causal annual mean home-advantage adaptation |
| `divisor_overall` | $D$ | `544.6134` | Logistic win-expectancy scale divisor |
| `G2` / `a_margin` / `b_margin` / `max_margin` | $G_2$ / $a$ / $b$ / $C$ | `1.8863` / `0.5631` / `0.9039` / `6` | Non-linear margin multiplier capped at 6 goals |

| $M_{25}$ Parameter (1D, 5-CV Full) | Home ($\lambda_h$) | Away ($\mu_a$) |
| :--- | :---: | :---: |
| Baseline Intercept ($\beta_0$) | `+0.4452` | `-0.0705` |
| Rating Slope ($\beta_{\text{diff}}$ on $\Delta r / 400$) | `+0.4588` | `-0.4949` |
| Neutral Venue Effect ($\beta_{\text{neutral}}$) | `-0.1134` | `+0.3063` |
| Dixon–Coles Correlation ($\rho$) | `-0.0461` | *(shared)* |

---

## 2. Decoupled Offensive–Defensive Model: `2EloODCac` + $M_{25}$

`2EloODCac` represents each national team by two conserved, zero-sum ratings—attacking capacity ($R_{\text{Off}}$) and defensive solidity ($R_{\text{Def}}$)—updated in $O(1)$ per match from asymmetric goal residuals $(g_A - \hat{\mu}_A)$ and $(g_B - \hat{\mu}_B)$ around baseline $\mu_{\text{base}} = 1.35$, with five competition-tier weights, goal-margin capping at $C = 3$ goals, and causal annual mean home-advantage adaptation $H_y^{\text{OD}}$ ($H_0^{\text{OD}} = 100$, $K_H^{\text{OD}} = 4.0$).

To compare teams across eras without rating inflation, `compute_2eloodcac.py` also computes the **Top-10 Consensus Expected Dominance Indices** ($\text{Index}_{\text{Off}}, \text{Index}_{\text{Def}} \in [0, 10]$ anchored to the trimmed mean of ranks 3–8 among active nations), yielding combined strength $Q = \frac{1}{2}(\text{Index}_{\text{Off}} + \text{Index}_{\text{Def}})$ and tactical tilt $\Delta_{\text{style}} = \text{Index}_{\text{Off}} - \text{Index}_{\text{Def}}$.

### `2EloODCac` Optimal Parameters

| Parameter | Symbol | Optimal Value | Description |
| :--- | :--- | :---: | :--- |
| `K_friendly_od` / `K_minor_od` | $K_{\text{friendly}}$ / $K_{\text{minor}}$ | `24.4761` / `24.4902` | Friendlies / minor tournaments |
| `K_qual_od` / `K_major_od` / `K_WC_od` | $K_{\text{qual}}$ / $K_{\text{major}}$ / $K_{\text{WC}}$ | `24.4904` / `29.5432` / `35.3248` | Qualifiers / continental / World Cup finals |
| `H_init_od` / `K_H_od` | $H_0^{\text{OD}}$ / $K_H^{\text{OD}}$ | `100.0` (fixed) / `4.0000` | Causal annual mean home-advantage adaptation |
| `divisor_od` / `mu` | $D_{\text{OD}}$ / $\mu_{\text{base}}$ | `1703.1960` / `1.35` (fixed) | Goal-expectation scale divisor and baseline |
| `G2_od` / `a_margin_od` / `b_margin_od` / `max_margin` | $G_2$ / $a$ / $b$ / $C$ | `1.2834` / `0.6440` / `0.1774` / `3` | Non-linear margin multiplier capped at 3 goals |

| $M_{25}$ Parameter (2D, 5-CV Full) | Home ($\lambda_h$) | Away ($\mu_a$) |
| :--- | :---: | :---: |
| Baseline Intercept ($\beta_0$) | `+0.5044` | `-0.0095` |
| Home Attack vs. Away Defense ($\tilde{\Delta r}_{\text{off}}$) | `+0.4326` | `-0.0965` |
| Away Attack vs. Home Defense ($\tilde{\Delta r}_{\text{def}}$) | `-0.0859` | `+0.4573` |
| Neutral Venue Effect ($\beta_{\text{neutral}}$) | `-0.1418` | `+0.2696` |
| Dixon–Coles Correlation ($\rho$) | `-0.0413` | *(shared)* |

---

## Requirements & Installation

- Python 3.8+
- `pandas`, `numpy`
- `kagglehub` *(optional, only if auto-downloading the Kaggle dataset)*

```bash
pip install pandas numpy
```

---

## Usage

### Scalar `1EloCac` + $M_{25}$ (`compute_1elocac.py`)
```bash
# Compute full 1872-2026 ratings, latest rankings, and annual H_y trajectory
python compute_1elocac.py
# -> data/results_1elocac.csv
# -> data/rankings_1elocac_latest.csv
# -> data/home_advantage_trajectory_1elocac.csv

# Forecast a fixture (neutral or home venue)
python compute_1elocac.py --predict "Spain" "Argentina" --neutral
python compute_1elocac.py --predict "Brazil" "Germany"
```

### Decoupled `2EloODCac` + $M_{25}$ (`compute_2eloodcac.py`)
```bash
# Compute full 1872-2026 offensive/defensive ratings, Top-10 tactical rankings, and H_y^OD trajectory
python compute_2eloodcac.py
# -> data/results_2eloodcac.csv
# -> data/rankings_2eloodcac_latest.csv
# -> data/home_advantage_trajectory_2eloodcac.csv

# Forecast a fixture with decoupled attack/defense ratings
python compute_2eloodcac.py --predict "Spain" "Argentina" --neutral

# Inspect a national team's current tactical profile (R_Off, R_Def, Index_Off, Index_Def, Q, Tilt)
python compute_2eloodcac.py --profile "Brazil"
```

### Programmatic Python API
```python
import pandas as pd
from compute_1elocac import compute_1elocac_ratings, predict_match_m25
from compute_2eloodcac import compute_2eloodcac_ratings, predict_match_m25_2d

df = pd.read_csv("data/results.csv")

# 1D Scalar Reference Model
_, rank_1d, _ = compute_1elocac_ratings(df)
r1 = dict(zip(rank_1d["team"], rank_1d["rating_1elocac"]))
pred_1d = predict_match_m25(r1["Spain"], r1["Argentina"], is_neutral=True)

# 2D Offensive-Defensive Model
_, rank_2d, _ = compute_2eloodcac_ratings(df)
r2 = rank_2d.set_index("team")
pred_2d = predict_match_m25_2d(
    r2.loc["Spain", "r_off"], r2.loc["Spain", "r_def"],
    r2.loc["Argentina", "r_off"], r2.loc["Argentina", "r_def"],
    is_neutral=True,
)
print(pred_2d["expected_goals_home"], pred_2d["expected_goals_away"])
```

---

## Input Data Requirements

The input CSV file (`data/results.csv`, archived snapshot spanning 30 November 1872 to 19 July 2026 across 49,520 international matches) must contain:
- `date`: Match date (`YYYY-MM-DD`).
- `home_team`, `away_team`: National team names.
- `home_score`, `away_score`: Full-time goals (unplayed rows with missing scores are skipped automatically).
- `tournament`: Tournament name (mapped into Friendly, Minor, Qualifier, Continental Major, and FIFA World Cup tiers).
- `neutral`: `FALSE`/`0` for home venue, `TRUE`/`1` for neutral venue.

---

## Automated Updates & Legacy 3-Elo Hybrid

The daily GitHub Actions workflow (`.github/workflows/check_kaggle.yml`) checks for updates to the Kaggle international football results dataset and automatically refreshes `compute_1elocac.py`, `compute_2eloodcac.py`, and the legacy `compute_3elo.py` outputs.

---

## License

Copyright (C) 2026 César Rennó-Costa.

This project is licensed under the **GNU General Public License v3.0 (GPLv3)**. See [LICENSE](LICENSE) or [GNU GPLv3](https://www.gnu.org/licenses/gpl-3.0.html) for full details.
