#!/usr/bin/env python3
"""
1EloCac Rating System & M25 Dixon-Coles Scoreline Predictor for International Football
======================================================================================

Standalone reference implementation of the regularized one-dimensional Elo architecture
(1EloCac) and linear Bivariate Dixon-Coles GLM (M25) for international men's football:

  - Five strictly monotonic competition-tier K-factors (Friendly -> World Cup Finals)
  - Non-linear goal-difference margin multiplier G(N) capped at C = 6 goals
  - Strictly causal annual self-adapting home advantage H_y updated at the end of each
    calendar year from the mean net Elo change of home teams across non-neutral fixtures
  - Parsimonious Independent Linear Bivariate Dixon-Coles GLM (M25) for exact scoreline
    and trichotomous (win / draw / loss) probability forecasting

Optimal Parameters (12-seed Optuna study, 2,400 trials on Folds 0-3, Winning Seed 111):
  Rating System (1EloCac, 10 free parameters):
    K_friendly      = 39.4252
    K_minor         = 39.4351
    K_qual          = 42.1598
    K_major         = 42.7264
    K_WC            = 45.3312
    H_init (1872)   = 100.0000 (fixed)
    K_H (annual)    = 0.1636   (mean non-neutral home Elo change per calendar year)
    divisor_overall = 544.6134
    G2              = 1.8863
    a_margin        = 0.5631
    b_margin        = 0.9039
    max_margin (C)  = 6 goals

  Predictive Regression Model (M25 Linear Bivariate Dixon-Coles GLM, 5-CV Full):
    Home (lambda_h) : beta_0 = +0.445154, beta_diff = +0.458769, beta_neutral = -0.113383
    Away (mu_a)     : beta_0 = -0.070453, beta_diff = -0.494864, beta_neutral = +0.306256
    Correlation     : rho    = -0.046141

Usage:
  1. Compute chronological 1EloCac ratings, latest rankings, and annual H_y trajectory:
       python compute_1elocac.py
       -> Generates:
            data/results_1elocac.csv
            data/rankings_1elocac_latest.csv
            data/home_advantage_trajectory_1elocac.csv

  2. Custom input/output CSV:
       python compute_1elocac.py my_matches.csv [custom_output.csv]

  3. Predict match outcome and exact scoreline probabilities (M25) using latest ratings:
       python compute_1elocac.py --predict "Spain" "Argentina" --neutral

Copyright (C) 2026 César Rennó-Costa

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program. If not, see <https://www.gnu.org/licenses/>.
"""

import argparse
import glob
import math
import os
import sys
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

# =============================================================================
# Optimal 1EloCac Parameters (Table 7, Winning Seed 111 — full Optuna precision)
# =============================================================================
DEFAULT_1ELOCAC_PARAMS: Dict[str, object] = {
    "K_friendly": 39.42516601603198,
    "K_minor": 39.43506154779161,
    "K_qual": 42.15984390261263,
    "K_major": 42.72639763512817,
    "K_WC": 45.33116107724414,
    "H_init": 100.0,
    "K_H": 0.16362834001425254,
    "adapt_mode": "mean",
    "H_max": 500.0,
    "divisor_overall": 544.6134053028836,
    "G2": 1.8862626973802304,
    "a_margin": 0.5630989678580446,
    "b_margin": 0.903904000018588,
    "max_margin": 6,
    "initial_rating": 1500.0,
}

# =============================================================================
# Optimal Fitted M25 Linear Bivariate Dixon-Coles GLM Parameters (Table 8)
# =============================================================================
DEFAULT_M25_GLM_PARAMS: Dict[str, object] = {
    "beta_home": (0.44515445, 0.45876898, -0.11338322),  # (beta_0, beta_diff, beta_neutral)
    "beta_away": (-0.07045278, -0.49486355, 0.30625551),
    "rho": -0.04614086,
}


def locate_dataset() -> str:
    """Locate the international football results dataset locally or via kagglehub."""
    candidates = [
        os.path.join("data", "results.csv"),
        os.path.join(".", "data", "results.csv"),
        "results.csv",
    ]
    for cand in candidates:
        if os.path.exists(cand):
            return os.path.abspath(cand)

    try:
        import kagglehub

        print("Dataset not found locally. Downloading latest Kaggle dataset...")
        dl_dir = kagglehub.dataset_download(
            "martj42/international-football-results-from-1872-to-2017"
        )
        csvs = glob.glob(os.path.join(dl_dir, "*.csv"))
        for f in csvs:
            if os.path.basename(f).lower() == "results.csv":
                return f
        if csvs:
            return csvs[0]
    except Exception as exc:
        print(f"Notice: kagglehub download unavailable ({exc}).")

    raise FileNotFoundError(
        "Could not locate 'data/results.csv'. Pass an input CSV path or install kagglehub."
    )


def _parse_neutral(val) -> int:
    if pd.isna(val):
        return 0
    if isinstance(val, (bool, np.bool_)):
        return int(val)
    s = str(val).strip().lower()
    if s in ("true", "1", "1.0", "yes", "y"):
        return 1
    return 0


def _get_ktier(tournament: object, params: Dict[str, object]) -> float:
    """Map tournament string to its monotonic competition-tier K-factor."""
    t = str(tournament).lower() if tournament and not pd.isna(tournament) else "friendly"
    if "world cup" in t:
        return float(params["K_qual"]) if ("qualif" in t or "qualification" in t) else float(params["K_WC"])
    if any(c in t for c in ["euro", "copa américa", "copa america", "african cup", "afcon", "asian cup", "gold cup"]):
        return float(params["K_qual"]) if ("qualif" in t or "qualification" in t) else float(params["K_major"])
    if "qualif" in t or "qualification" in t:
        return float(params["K_qual"])
    if "friendly" in t:
        return float(params["K_friendly"])
    return float(params["K_minor"])


def compute_1elocac_ratings(
    df: pd.DataFrame,
    params: Optional[Dict[str, object]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Compute chronological 1EloCac ratings across international football matches.

    Returns
    -------
    df_rated : pd.DataFrame
        Input match records augmented with pre/post ratings, rating difference, and H_y.
    df_rankings : pd.DataFrame
        Latest national-team leaderboard sorted descending by 1EloCac rating.
    df_h_traj : pd.DataFrame
        Annual home-advantage trajectory H_y (both native D-scale and D=400 equivalent).
    """
    p = DEFAULT_1ELOCAC_PARAMS.copy()
    if params:
        p.update(params)

    G2 = float(p["G2"])
    a_m = float(p["a_margin"])
    b_m = float(p["b_margin"])
    max_m = int(p["max_margin"]) if p["max_margin"] is not None else None
    div = float(p["divisor_overall"])
    H_init = float(p["H_init"])
    K_H = float(p["K_H"])
    H_max = float(p["H_max"])
    adapt_mode = str(p["adapt_mode"]).lower().strip()
    init_r = float(p["initial_rating"])

    df_calc = df.copy()
    df_calc["home_score"] = pd.to_numeric(df_calc["home_score"], errors="coerce")
    df_calc["away_score"] = pd.to_numeric(df_calc["away_score"], errors="coerce")
    n_before = len(df_calc)
    df_calc = df_calc.dropna(subset=["home_score", "away_score"]).copy()
    if len(df_calc) < n_before:
        print(f"Skipped {n_before - len(df_calc)} unplayed/incomplete fixtures without scores.")

    df_calc["home_score"] = df_calc["home_score"].astype(int)
    df_calc["away_score"] = df_calc["away_score"].astype(int)
    df_calc["date"] = pd.to_datetime(df_calc["date"])
    df_calc = df_calc.sort_values("date", kind="mergesort").reset_index(drop=True)
    years = df_calc["date"].dt.year.values

    teams = sorted(set(df_calc["home_team"]).union(set(df_calc["away_team"])))
    r_elo: Dict[str, float] = {t: init_r for t in teams}
    match_count: Dict[str, int] = {t: 0 for t in teams}
    last_date: Dict[str, pd.Timestamp] = {}

    pre_h, pre_a = [], []
    post_h, post_a = [], []
    h_used = []
    h_yearly_records = []

    H_curr = max(0.0, min(H_max, H_init))
    prev_yr = int(years[0]) if len(years) > 0 else 1872
    yr_delta_sum = 0.0
    yr_non_neutral_cnt = 0

    for idx, row in enumerate(df_calc.itertuples()):
        yr = int(years[idx])
        if yr != prev_yr:
            h_yearly_records.append(
                {
                    "year": prev_yr,
                    "H_used": H_curr,
                    "H_rescaled_D400": H_curr * 400.0 / div,
                    "non_neutral_matches": yr_non_neutral_cnt,
                    "mean_home_delta_R": (yr_delta_sum / yr_non_neutral_cnt) if yr_non_neutral_cnt > 0 else 0.0,
                }
            )
            if yr_non_neutral_cnt > 0:
                signal = (yr_delta_sum / yr_non_neutral_cnt) if adapt_mode == "mean" else yr_delta_sum
                H_curr = max(0.0, min(H_max, H_curr + K_H * signal))
            yr_delta_sum = 0.0
            yr_non_neutral_cnt = 0
            prev_yr = yr

        h, a = row.home_team, row.away_team
        gh, ga = int(row.home_score), int(row.away_score)
        neutral = _parse_neutral(getattr(row, "neutral", 0))
        tourn = getattr(row, "tournament", "Friendly")

        rh, ra = r_elo[h], r_elo[a]
        pre_h.append(rh)
        pre_a.append(ra)
        h_used.append(H_curr)

        h_adv = H_curr if neutral == 0 else 0.0
        exp_val = max(-100.0, min(100.0, (ra - (rh + h_adv)) / div))
        we_h = 1.0 / (1.0 + 10.0 ** exp_val)
        sh = 1.0 if gh > ga else (0.0 if gh < ga else 0.5)

        margin = abs(gh - ga)
        n_eff = min(margin, max_m) if max_m is not None else margin
        if n_eff <= 1:
            G = 1.0
        elif n_eff == 2:
            G = G2
        else:
            G = a_m + b_m * float(n_eff)

        k_eff = _get_ktier(tourn, p) * G
        delta_h = k_eff * (sh - we_h)

        r_elo[h] = rh + delta_h
        r_elo[a] = ra - delta_h
        match_count[h] += 1
        match_count[a] += 1
        last_date[h] = row.date
        last_date[a] = row.date

        post_h.append(r_elo[h])
        post_a.append(r_elo[a])

        if neutral == 0:
            yr_delta_sum += delta_h
            yr_non_neutral_cnt += 1

    # Record final year in H trajectory
    if len(years) > 0:
        h_yearly_records.append(
            {
                "year": prev_yr,
                "H_used": H_curr,
                "H_rescaled_D400": H_curr * 400.0 / div,
                "non_neutral_matches": yr_non_neutral_cnt,
                "mean_home_delta_R": (yr_delta_sum / yr_non_neutral_cnt) if yr_non_neutral_cnt > 0 else 0.0,
            }
        )

    df_calc["pre_elo_home"] = pre_h
    df_calc["pre_elo_away"] = pre_a
    df_calc["elo_diff"] = np.array(pre_h) - np.array(pre_a)
    df_calc["post_elo_home"] = post_h
    df_calc["post_elo_away"] = post_a
    df_calc["home_advantage_H"] = h_used

    ranking_rows = [
        {
            "team": t,
            "rating_1elocac": round(r_elo[t], 2),
            "matches_played": match_count[t],
            "last_match_date": last_date[t].strftime("%Y-%m-%d"),
        }
        for t in teams
    ]
    df_rankings = (
        pd.DataFrame(ranking_rows)
        .sort_values("rating_1elocac", ascending=False)
        .reset_index(drop=True)
    )
    df_rankings.insert(0, "rank", np.arange(1, len(df_rankings) + 1))

    df_h_traj = pd.DataFrame(h_yearly_records)
    return df_calc, df_rankings, df_h_traj


def _poisson_pmf(max_goals: int, lam: float) -> np.ndarray:
    g = np.arange(max_goals + 1)
    pmf = np.array([math.exp(-lam) * (lam ** k) / math.factorial(k) for k in g], dtype=float)
    s = pmf.sum()
    return pmf / s if s > 1e-12 else np.ones(max_goals + 1) / float(max_goals + 1)


def predict_match_m25(
    rating_home: float,
    rating_away: float,
    is_neutral: bool = False,
    max_goals: int = 10,
    glm_params: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """
    Forecast expected goals, win/draw/loss probabilities, and exact scoreline matrix
    using the fitted M25 Linear Bivariate Dixon-Coles GLM coupled to 1EloCac.
    """
    gp = DEFAULT_M25_GLM_PARAMS.copy()
    if glm_params:
        gp.update(glm_params)

    bh = np.array(gp["beta_home"], dtype=float)
    ba = np.array(gp["beta_away"], dtype=float)
    rho = float(gp["rho"])

    x = np.array([1.0, (float(rating_home) - float(rating_away)) / 400.0, 1.0 if is_neutral else 0.0])
    lam_h = max(1e-4, min(20.0, math.exp(max(-10.0, min(10.0, float(np.dot(x, bh)))))))
    mu_a = max(1e-4, min(20.0, math.exp(max(-10.0, min(10.0, float(np.dot(x, ba)))))))

    joint = np.outer(_poisson_pmf(max_goals, lam_h), _poisson_pmf(max_goals, mu_a))
    tau = np.ones_like(joint)
    tau[0, 0] = 1.0 - lam_h * mu_a * rho
    tau[0, 1] = 1.0 + lam_h * rho
    tau[1, 0] = 1.0 + mu_a * rho
    tau[1, 1] = 1.0 - rho
    joint = np.maximum(0.0, joint * tau)
    joint /= joint.sum()

    p_home = float(np.sum(np.tril(joint, -1)))
    p_draw = float(np.sum(np.diag(joint)))
    p_away = float(np.sum(np.triu(joint, 1)))

    flat_idx = np.argsort(joint.ravel())[::-1][:5]
    top_scores = [
        (int(i // (max_goals + 1)), int(i % (max_goals + 1)), float(joint.ravel()[i]))
        for i in flat_idx
    ]

    return {
        "expected_goals_home": lam_h,
        "expected_goals_away": mu_a,
        "p_home_win": p_home,
        "p_draw": p_draw,
        "p_away_win": p_away,
        "top_scorelines": top_scores,
        "scoreline_matrix": joint,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compute 1EloCac international football ratings and forecast matches with M25 Dixon-Coles GLM."
    )
    parser.add_argument("input_csv", nargs="?", default=None, help="Path to match results CSV (default: data/results.csv)")
    parser.add_argument("output_csv", nargs="?", default=None, help="Path to output rated CSV (default: data/<stem>_1elocac.csv)")
    parser.add_argument("--adapt-mode", choices=["mean", "sum"], default="mean", help="Annual H_y feedback mode (default: mean)")
    parser.add_argument("--cap", type=int, default=6, help="Goal-difference cap C (default: 6; use 0 for uncapped)")
    parser.add_argument("--predict", nargs=2, metavar=("HOME_TEAM", "AWAY_TEAM"), help="Predict a fixture using latest 1EloCac ratings + M25")
    parser.add_argument("--neutral", action="store_true", help="Flag fixture as neutral venue (used with --predict)")
    args = parser.parse_args()

    input_file = args.input_csv or locate_dataset()
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found.")
        sys.exit(1)

    if args.output_csv:
        output_file = args.output_csv
    else:
        base, ext = os.path.splitext(os.path.basename(input_file))
        output_file = os.path.join("data", f"{base}_1elocac{ext or '.csv'}")

    out_dir = os.path.dirname(output_file) or "."
    os.makedirs(out_dir, exist_ok=True)

    params = DEFAULT_1ELOCAC_PARAMS.copy()
    params["adapt_mode"] = args.adapt_mode
    params["max_margin"] = None if args.cap <= 0 else args.cap

    print("=" * 80)
    print(" 1EloCac Reference Rating Calculator & M25 Predictor (International Football)")
    print(" Copyright (C) 2026 César Rennó-Costa (GPLv3 License)")
    print("=" * 80)
    print(f"Input file  : {os.path.abspath(input_file)}")
    print(f"Config      : adapt_mode={params['adapt_mode']}, K_H={params['K_H']}, H_0={params['H_init']}, cap C={params['max_margin']}")

    df = pd.read_csv(input_file)
    df_rated, df_rankings, df_h_traj = compute_1elocac_ratings(df, params=params)

    if args.predict:
        home_t, away_t = args.predict
        rmap = dict(zip(df_rankings["team"], df_rankings["rating_1elocac"]))
        missing = [t for t in (home_t, away_t) if t not in rmap]
        if missing:
            print(f"Error: Team(s) not found in dataset: {missing}")
            sys.exit(1)
        rh, ra = rmap[home_t], rmap[away_t]
        pred = predict_match_m25(rh, ra, is_neutral=args.neutral)
        venue = "Neutral venue" if args.neutral else f"Home venue ({home_t})"
        print(f"\nFixture Forecast ({venue}): {home_t} ({rh:.2f}) vs {away_t} ({ra:.2f})")
        print(f"  Expected Goals : {home_t} {pred['expected_goals_home']:.2f} - {pred['expected_goals_away']:.2f} {away_t}")
        print(f"  Outcome Probs  : {home_t} Win {pred['p_home_win']*100:.1f}% | Draw {pred['p_draw']*100:.1f}% | {away_t} Win {pred['p_away_win']*100:.1f}%")
        print("  Top 5 Scorelines:")
        for gh, ga, prob in pred["top_scorelines"]:
            print(f"    {gh}-{ga} : {prob*100:.2f}%")
        return

    rankings_file = os.path.join(out_dir, "rankings_1elocac_latest.csv")
    h_traj_file = os.path.join(out_dir, "home_advantage_trajectory_1elocac.csv")

    df_rated.to_csv(output_file, index=False)
    df_rankings.to_csv(rankings_file, index=False)
    df_h_traj.to_csv(h_traj_file, index=False)

    print(f"\nProcessed {len(df_rated):,} matches across {len(df_rankings)} national teams.")
    print(f"Saved match ratings       -> {os.path.abspath(output_file)}")
    print(f"Saved latest rankings     -> {os.path.abspath(rankings_file)}")
    print(f"Saved annual H trajectory -> {os.path.abspath(h_traj_file)}")
    print("\nTop 10 National Teams (Latest 1EloCac Ratings):")
    print(df_rankings.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
