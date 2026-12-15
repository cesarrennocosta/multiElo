#!/usr/bin/env python3
"""
2EloODCac Rating System & M25 Bivariate Dixon-Coles Scoreline Predictor
=======================================================================

Standalone reference implementation of the regularized two-dimensional
offensive-defensive Elo architecture (2EloODCac), cross-era Top-10 Expected
Dominance normalization, and linear Bivariate Dixon-Coles GLM (M25) for
international men's football:

  - Symmetric zero-sum goal-residual updates tracking Offensive (R_Off) and
    Defensive (R_Def) ratings independently (O(1) per match)
  - Five monotonic competition-tier K-factors (Friendly -> World Cup Finals)
  - Non-linear goal-difference margin multiplier G(N) capped at C = 3 goals
  - Strictly causal annual self-adapting home advantage H_y^OD updated at the
    end of each calendar year from the mean net offensive and defensive rating
    change of home teams across non-neutral fixtures
  - Cross-era Top-10 Consensus Expected Dominance normalization (0..10 scale)
    yielding combined quality Q and tactical tilt (Index_Off - Index_Def)
  - Linear Bivariate Dixon-Coles GLM (M25, 9 parameters) for exact scoreline
    and three-way (win / draw / loss) probability forecasting

Optimal Parameters (balanced 1950-2026 4-CV optimization pool, Fold 4 unseen):
  Rating System (2EloODCac, 11 estimated parameters + fixed H_0, mu_base, C):
    K_friendly_od   = 24.4761
    K_minor_od      = 24.4902
    K_qual_od       = 24.4904
    K_major_od      = 29.5432
    K_WC_od         = 35.3248
    H_init_od       = 100.0000 (fixed, 1872)
    K_H_od          = 4.0000   (annual mean home delta_R)
    divisor_od      = 1703.1960
    mu_base         = 1.35     (fixed)
    G2_od           = 1.2834
    a_margin_od     = 0.6440
    b_margin_od     = 0.1774
    max_margin (C)  = 3 goals

  Predictive Regression Model (M25 Linear Bivariate Dixon-Coles GLM, 5-CV Full):
    Home (lambda_h) : const=+0.504373, diff_off=+0.432604, diff_def=-0.085867, neutral=-0.141798
    Away (mu_a)     : const=-0.009451, diff_off=-0.096466, diff_def=+0.457346, neutral=+0.269597
    Correlation     : rho=-0.041349

Usage:
  1. Compute chronological 2EloODCac ratings, latest tactical rankings, and H_y^OD trajectory:
       python compute_2eloodcac.py
       -> Generates:
            data/results_2eloodcac.csv
            data/rankings_2eloodcac_latest.csv
            data/home_advantage_trajectory_2eloodcac.csv

  2. Custom input/output CSV:
       python compute_2eloodcac.py my_matches.csv [custom_output.csv]

  3. Predict match outcome and exact scoreline probabilities (M25) using latest ratings:
       python compute_2eloodcac.py --predict "Spain" "Argentina" --neutral

  4. Inspect a national team's current tactical profile:
       python compute_2eloodcac.py --profile "Brazil"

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
# Optimal 2EloODCac Parameters (Table 3, full double precision)
# =============================================================================
DEFAULT_2ELOODCAC_PARAMS: Dict[str, object] = {
    "K_friendly_od": 24.476061977371014,
    "K_minor_od": 24.49018197416705,
    "K_qual_od": 24.490441688637137,
    "K_major_od": 29.54315483101898,
    "K_WC_od": 35.32482358731949,
    "H_init_od": 100.0,
    "K_H_od": 4.0,
    "H_agg_mode": "mean",
    "divisor_od": 1703.1959598265023,
    "mu": 1.35,
    "G2_od": 1.2834051719908348,
    "a_margin_od": 0.6440307182160346,
    "b_margin_od": 0.1773978032648036,
    "max_margin": 3,
    "initial_rating": 1500.0,
}

# =============================================================================
# Optimal Fitted M25 Linear Bivariate Dixon-Coles GLM Parameters (5-CV Full)
# =============================================================================
DEFAULT_M25_2D_GLM_PARAMS: Dict[str, object] = {
    # (const, diff_off / 400, diff_def / 400, neutral)
    "beta_home": (
        0.5043725547168507,
        0.4326042361872533,
        -0.08586666896861798,
        -0.14179828254277696,
    ),
    "beta_away": (
        -0.009451340406306807,
        -0.09646610646743263,
        0.45734647319666294,
        0.2695968992108813,
    ),
    "rho": -0.041349199903175315,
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
        return float(params["K_qual_od"]) if ("qualif" in t or "qualification" in t) else float(params["K_WC_od"])
    if any(c in t for c in ["euro", "copa américa", "copa america", "african cup", "afcon", "asian cup", "gold cup"]):
        return float(params["K_qual_od"]) if ("qualif" in t or "qualification" in t) else float(params["K_major_od"])
    if "qualif" in t or "qualification" in t:
        return float(params["K_qual_od"])
    if "friendly" in t:
        return float(params["K_friendly_od"])
    return float(params["K_minor_od"])


def compute_top10_indices(
    r_off: Dict[str, float],
    r_def: Dict[str, float],
    active_teams,
    divisor_od: float = float(DEFAULT_2ELOODCAC_PARAMS["divisor_od"]),
) -> Tuple[Dict[str, float], Dict[str, float], float, float]:
    """
    Compute cross-era Top-10 Consensus Expected Dominance Indices (0..10 scale)
    using trimmed elite anchors (arithmetic mean of ranks 3 through 8 among active teams).
    """
    active = list(active_teams)
    off_sorted = sorted((r_off[t] for t in active), reverse=True)
    def_sorted = sorted((r_def[t] for t in active), reverse=True)

    anchor_off = float(np.mean(off_sorted[2:8])) if len(off_sorted) >= 8 else float(np.mean(off_sorted))
    anchor_def = float(np.mean(def_sorted[2:8])) if len(def_sorted) >= 8 else float(np.mean(def_sorted))

    idx_off = {
        t: 10.0 / (1.0 + 10.0 ** ((anchor_off - r_off[t]) / divisor_od))
        for t in r_off
    }
    idx_def = {
        t: 10.0 / (1.0 + 10.0 ** ((anchor_def - r_def[t]) / divisor_od))
        for t in r_def
    }
    return idx_off, idx_def, anchor_off, anchor_def


def compute_2eloodcac_ratings(
    df: pd.DataFrame,
    params: Optional[Dict[str, object]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Compute chronological 2EloODCac ratings across international football matches.

    Returns
    -------
    df_rated : pd.DataFrame
        Input match records augmented with pre/post offensive and defensive ratings,
        matchup differentials (diff_off, diff_def), and causal home advantage H_y_od.
    df_rankings : pd.DataFrame
        Latest national-team leaderboard sorted descending by combined quality Q,
        reporting raw R_Off/R_Def and normalized Top-10 indices (Index_Off, Index_Def, Q, Tilt).
    df_h_traj : pd.DataFrame
        Annual home-advantage trajectory H_y^OD.
    """
    p = DEFAULT_2ELOODCAC_PARAMS.copy()
    if params:
        p.update(params)

    g2_v = float(p["G2_od"])
    am_v = float(p["a_margin_od"])
    bm_v = float(p["b_margin_od"])
    max_m = int(p["max_margin"]) if p["max_margin"] is not None else None
    Ds = float(p["divisor_od"])
    mu = float(p["mu"])
    H_y = max(0.0, float(p["H_init_od"]))
    K_H = float(p["K_H_od"])
    agg_mode = str(p["H_agg_mode"]).lower().strip()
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
    r_off: Dict[str, float] = {t: init_r for t in teams}
    r_def: Dict[str, float] = {t: init_r for t in teams}
    match_count: Dict[str, int] = {t: 0 for t in teams}
    last_date: Dict[str, pd.Timestamp] = {}

    oh, oa, dh, da = [], [], [], []
    post_oh, post_oa, post_dh, post_da = [], [], [], []
    hy_list = []
    h_yearly_records = []

    cur_yr = int(years[0]) if len(years) > 0 else 1872
    yr_deltas = []

    for idx, row in enumerate(df_calc.itertuples()):
        yr = int(years[idx])
        if yr != cur_yr:
            h_yearly_records.append(
                {
                    "year": cur_yr,
                    "H_y_od": H_y,
                    "non_neutral_matches": len(yr_deltas),
                    "mean_home_delta_R": float(np.mean(yr_deltas)) if len(yr_deltas) > 0 else 0.0,
                }
            )
            if len(yr_deltas) > 0:
                phi = float(np.sum(yr_deltas)) if agg_mode == "sum" else float(np.mean(yr_deltas))
                H_y = max(0.0, H_y + K_H * phi)
            yr_deltas = []
            cur_yr = yr

        h, a = row.home_team, row.away_team
        gh, ga = float(row.home_score), float(row.away_score)
        neutral = _parse_neutral(getattr(row, "neutral", 0))
        tourn = getattr(row, "tournament", "Friendly")

        oh.append(r_off[h])
        oa.append(r_off[a])
        dh.append(r_def[h])
        da.append(r_def[a])
        hy_list.append(H_y)

        h_adv = H_y if neutral == 0 else 0.0
        margin = abs(gh - ga)
        n_eff = min(margin, max_m) if max_m is not None else margin
        if n_eff <= 1:
            g_mult = 1.0
        elif n_eff == 2:
            g_mult = g2_v
        else:
            g_mult = am_v + bm_v * float(n_eff)

        exp_h = max(-3.0, min(3.0, (r_off[h] - r_def[a] + h_adv) / Ds))
        lh = max(0.01, min(15.0, mu * (10.0 ** exp_h)))
        exp_a = max(-3.0, min(3.0, (r_off[a] - (r_def[h] + h_adv)) / Ds))
        la = max(0.01, min(15.0, mu * (10.0 ** exp_a)))

        k_eff = _get_ktier(tourn, p) * g_mult
        d_off_h = k_eff * (gh - lh)
        d_def_h = k_eff * (la - ga)

        r_off[h] += d_off_h
        r_def[a] -= d_off_h
        r_off[a] -= d_def_h
        r_def[h] += d_def_h

        post_oh.append(r_off[h])
        post_oa.append(r_off[a])
        post_dh.append(r_def[h])
        post_da.append(r_def[a])

        match_count[h] += 1
        match_count[a] += 1
        last_date[h] = row.date
        last_date[a] = row.date

        if neutral == 0:
            yr_deltas.append(0.5 * (d_off_h + d_def_h))

    if len(years) > 0:
        h_yearly_records.append(
            {
                "year": cur_yr,
                "H_y_od": H_y,
                "non_neutral_matches": len(yr_deltas),
                "mean_home_delta_R": float(np.mean(yr_deltas)) if len(yr_deltas) > 0 else 0.0,
            }
        )

    df_calc["pre_off_home"] = oh
    df_calc["pre_off_away"] = oa
    df_calc["pre_def_home"] = dh
    df_calc["pre_def_away"] = da
    df_calc["diff_off"] = np.array(oh) - np.array(da)
    df_calc["diff_def"] = np.array(oa) - np.array(dh)
    df_calc["post_off_home"] = post_oh
    df_calc["post_off_away"] = post_oa
    df_calc["post_def_home"] = post_dh
    df_calc["post_def_away"] = post_da
    df_calc["H_y_od"] = hy_list

    # Latest active-team Top-10 Consensus Expected Dominance normalization (24-month activity window)
    latest_dt = df_calc["date"].max()
    cutoff_dt = latest_dt - pd.Timedelta(days=730)
    active_teams = [t for t in teams if last_date[t] >= cutoff_dt]
    if len(active_teams) < 10:
        active_teams = teams

    idx_off, idx_def, _, _ = compute_top10_indices(r_off, r_def, active_teams, divisor_od=Ds)

    ranking_rows = []
    for t in teams:
        io = idx_off[t]
        id_ = idx_def[t]
        ranking_rows.append(
            {
                "team": t,
                "r_off": round(r_off[t], 2),
                "r_def": round(r_def[t], 2),
                "index_off": round(io, 3),
                "index_def": round(id_, 3),
                "strength_Q": round(0.5 * (io + id_), 3),
                "tactical_tilt": round(io - id_, 3),
                "active_24m": last_date[t] >= cutoff_dt,
                "matches_played": match_count[t],
                "last_match_date": last_date[t].strftime("%Y-%m-%d"),
            }
        )
    df_rankings = (
        pd.DataFrame(ranking_rows)
        .sort_values(["active_24m", "strength_Q"], ascending=[False, False])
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


def predict_match_m25_2d(
    off_home: float,
    def_home: float,
    off_away: float,
    def_away: float,
    is_neutral: bool = False,
    max_goals: int = 10,
    glm_params: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """
    Forecast expected goals, win/draw/loss probabilities, and exact scoreline matrix
    using the fitted M25 Linear Bivariate Dixon-Coles GLM coupled to 2EloODCac.
    """
    gp = DEFAULT_M25_2D_GLM_PARAMS.copy()
    if glm_params:
        gp.update(glm_params)

    bh = np.array(gp["beta_home"], dtype=float)
    ba = np.array(gp["beta_away"], dtype=float)
    rho = float(gp["rho"])

    diff_off = (float(off_home) - float(def_away)) / 400.0
    diff_def = (float(off_away) - float(def_home)) / 400.0
    x = np.array([1.0, diff_off, diff_def, 1.0 if is_neutral else 0.0], dtype=float)

    lam_h = max(1e-4, min(20.0, math.exp(max(-10.0, min(10.0, float(np.dot(x, bh)))))))
    lam_a = max(1e-4, min(20.0, math.exp(max(-10.0, min(10.0, float(np.dot(x, ba)))))))

    pmf_h = _poisson_pmf(max_goals, lam_h)
    pmf_a = _poisson_pmf(max_goals, lam_a)
    mat = np.outer(pmf_h, pmf_a)

    # Dixon-Coles low-score dependence adjustment
    mat[0, 0] *= max(0.0, 1.0 - lam_h * lam_a * rho)
    mat[0, 1] *= max(0.0, 1.0 + lam_h * rho)
    mat[1, 0] *= max(0.0, 1.0 + lam_a * rho)
    mat[1, 1] *= max(0.0, 1.0 - rho)
    total = mat.sum()
    if total > 1e-12:
        mat /= total

    p_home = float(np.sum(np.tril(mat, k=-1)))
    p_draw = float(np.sum(np.diag(mat)))
    p_away = float(np.sum(np.triu(mat, k=1)))

    flat_idx = np.argsort(mat.ravel())[::-1][:5]
    top_scores = [
        (int(i // (max_goals + 1)), int(i % (max_goals + 1)), float(mat.ravel()[i]))
        for i in flat_idx
    ]

    return {
        "expected_goals_home": lam_h,
        "expected_goals_away": lam_a,
        "p_home_win": p_home,
        "p_draw": p_draw,
        "p_away_win": p_away,
        "scoreline_matrix": mat,
        "top_scorelines": top_scores,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compute 2EloODCac offensive-defensive international football ratings and M25 scoreline forecasts."
    )
    parser.add_argument("input_csv", nargs="?", default=None, help="Path to international matches CSV (default: data/results.csv)")
    parser.add_argument("output_csv", nargs="?", default=None, help="Path for rated matches output CSV (default: data/results_2eloodcac.csv)")
    parser.add_argument("--cap", type=int, default=3, help="Goal-difference saturation ceiling C (default: 3; use -1 for uncapped)")
    parser.add_argument("--predict", nargs=2, metavar=("HOME", "AWAY"), help="Forecast a fixture between two national teams using latest 2EloODCac ratings")
    parser.add_argument("--neutral", action="store_true", help="Evaluate --predict fixture at a neutral venue")
    parser.add_argument("--profile", type=str, default=None, help="Display the latest tactical profile for a national team")
    args = parser.parse_args()

    input_path = args.input_csv if args.input_csv else locate_dataset()
    output_path = args.output_csv if args.output_csv else os.path.join("data", "results_2eloodcac.csv")

    print(f"Loading international football dataset from: {input_path}")
    df_raw = pd.read_csv(input_path)

    params = DEFAULT_2ELOODCAC_PARAMS.copy()
    params["max_margin"] = None if args.cap < 0 else args.cap

    print(
        f"Computing 2EloODCac ratings (C={params['max_margin']}, H_0={params['H_init_od']}, "
        f"K_H={params['K_H_od']}, D_OD={params['divisor_od']:.2f})..."
    )
    df_rated, df_rankings, df_h_traj = compute_2eloodcac_ratings(df_raw, params=params)

    if args.profile:
        sub = df_rankings[df_rankings["team"].str.lower() == args.profile.strip().lower()]
        if len(sub) == 0:
            print(f"Error: Team '{args.profile}' not found in dataset.")
            sys.exit(1)
        r = sub.iloc[0]
        print(f"\n2EloODCac Tactical Profile: {r['team']} (as of {r['last_match_date']})")
        print(f"  Global Rank (Q)     : #{int(r['rank'])}")
        print(f"  Raw Ratings         : R_Off = {r['r_off']:.2f} | R_Def = {r['r_def']:.2f}")
        print(f"  Top-10 Indices      : Index_Off = {r['index_off']:.3f} | Index_Def = {r['index_def']:.3f}")
        print(f"  Combined Strength Q : {r['strength_Q']:.3f}")
        print(f"  Tactical Tilt       : {r['tactical_tilt']:+.3f} ({'Attack-Tilted' if r['tactical_tilt'] > 0 else 'Defense-Tilted'})")
        return

    if args.predict:
        home_team, away_team = args.predict
        rmap = {r.team.lower(): r for r in df_rankings.itertuples()}
        if home_team.lower() not in rmap or away_team.lower() not in rmap:
            print(f"Error: Could not find '{home_team}' or '{away_team}' in dataset.")
            sys.exit(1)
        rh = rmap[home_team.lower()]
        ra = rmap[away_team.lower()]
        pred = predict_match_m25_2d(
            rh.r_off, rh.r_def, ra.r_off, ra.r_def, is_neutral=args.neutral
        )
        venue_str = "Neutral Venue" if args.neutral else f"Home: {rh.team}"
        print(f"\n2EloODCac + M25 Match Forecast ({venue_str})")
        print(f"  {rh.team:20s}: R_Off={rh.r_off:.1f}, R_Def={rh.r_def:.1f} (Q={rh.strength_Q:.2f}, Tilt={rh.tactical_tilt:+.2f})")
        print(f"  {ra.team:20s}: R_Off={ra.r_off:.1f}, R_Def={ra.r_def:.1f} (Q={ra.strength_Q:.2f}, Tilt={ra.tactical_tilt:+.2f})")
        print(f"  Expected Goals      : {pred['expected_goals_home']:.2f} - {pred['expected_goals_away']:.2f}")
        print(
            f"  Outcome Prob.       : {rh.team} {100*pred['p_home_win']:.1f}% | "
            f"Draw {100*pred['p_draw']:.1f}% | {ra.team} {100*pred['p_away_win']:.1f}%"
        )
        top_str = ", ".join(f"{gh}-{ga} ({100*prob:.1f}%)" for gh, ga, prob in pred["top_scorelines"])
        print(f"  Top 5 Scorelines    : {top_str}")
        return

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df_rated.to_csv(output_path, index=False)

    out_dir = os.path.dirname(output_path) or "."
    rank_path = os.path.join(out_dir, "rankings_2eloodcac_latest.csv")
    h_path = os.path.join(out_dir, "home_advantage_trajectory_2eloodcac.csv")
    df_rankings.to_csv(rank_path, index=False)
    df_h_traj.to_csv(h_path, index=False)

    print(f"Saved rated matches ({len(df_rated):,} fixtures) to: {output_path}")
    print(f"Saved latest tactical rankings ({len(df_rankings)} teams) to: {rank_path}")
    print(f"Saved annual H_y^OD trajectory ({len(df_h_traj)} years) to: {h_path}")
    print("\nTop 10 Active National Teams (2EloODCac Combined Strength Q):")
    print(df_rankings.head(10)[["rank", "team", "r_off", "r_def", "index_off", "index_def", "strength_Q", "tactical_tilt"]].to_string(index=False))


if __name__ == "__main__":
    main()
