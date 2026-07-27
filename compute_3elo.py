#!/usr/bin/env python3
"""
3-Elo Hybrid Rating Calculator for International Football
=========================================================

Computes dynamic 3-Elo Hybrid ratings (Overall, Offensive, and Defensive Elo)
for international football match datasets.

Model Architecture: 3-Elo (Hybrid)
Optimization: Fast Horizon Standard Loss (no ESD penalty)
Optimal Parameters:
  - Base K-factor (K_base): 24.0078
  - Competitive Overall Multiplier (M_overall): 1.9190
  - Home Advantage (Overall, H_overall): 288.3705
  - Divisor (Overall, divisor_overall): 391.7706
  - Competitive Style Multiplier (M_style): 1.0745
  - Home Advantage (Style, H_style): 64.0905
  - Divisor (Style, divisor_style): 1380.4295
  - Style K-factor Scale (K_scale): 1.0471

Usage:
  1. Default (reads from ./data/results.csv by default, or downloads latest Kaggle dataset):
     python compute_3elo.py
     -> Produces 'data/results_3elo.csv'

  2. Specify input CSV file:
     python compute_3elo.py my_matches.csv
     -> Produces 'data/my_matches_3elo.csv'

  3. Specify input and output CSV files:
     python compute_3elo.py my_matches.csv custom_output.csv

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

import sys
import os
import glob
import pandas as pd
import numpy as np
from typing import Dict, Tuple


def download_kaggle_dataset() -> str:
    """
    Locates the international football results dataset.
    Reads from the local ./data folder by default, falls back to downloading
    from Kaggle via kagglehub if unavailable, or checks root fallback paths.

    Returns:
        str: Path to the dataset CSV file.
    """
    # 1. Check local ./data directory first
    data_dir_candidates = [
        os.path.join("data", "results.csv"),
        os.path.join(".", "data", "results.csv"),
        os.path.join("data", "world_cup_features_dataset_with_ratings.csv"),
        os.path.join("data", "world_cup_features_dataset.csv"),
    ]
    for candidate in data_dir_candidates:
        if os.path.exists(candidate):
            print(f"Using local dataset from ./data folder: {os.path.abspath(candidate)}")
            return candidate

    # 2. Try Kaggle download via kagglehub if available
    try:
        import kagglehub
        print("Dataset not found in ./data. Downloading latest dataset from Kaggle (martj42/international-football-results-from-1872-to-2017)...")
        download_path = kagglehub.dataset_download("martj42/international-football-results-from-1872-to-2017")
        print(f"Dataset downloaded to directory: {download_path}")
        
        csv_files = glob.glob(os.path.join(download_path, "*.csv"))
        results_file = None
        for f in csv_files:
            if "results.csv" in os.path.basename(f).lower():
                results_file = f
                break
                
        if results_file is None and csv_files:
            results_file = csv_files[0]
            
        if results_file and os.path.exists(results_file):
            print(f"Using downloaded Kaggle dataset: {results_file}")
            return results_file
    except Exception as e:
        print(f"Notice: kagglehub download unavailable ({e}). Checking local fallback CSV files...")

    # 3. Fallback to root local CSV files
    local_candidates = [
        "results.csv",
        "world_cup_features_dataset_with_ratings.csv",
        "world_cup_features_dataset.csv"
    ]
    for candidate in local_candidates:
        if os.path.exists(candidate):
            print(f"Using local match dataset fallback: {os.path.abspath(candidate)}")
            return candidate

    raise FileNotFoundError(
        "Could not locate dataset in ./data folder, download via kagglehub, or locate local fallback CSV file (results.csv)."
    )


def compute_3elo_hybrid_ratings(
    df: pd.DataFrame,
    K_base: float = 24.007799,
    M_overall: float = 1.919016,
    H_overall: float = 288.370485,
    divisor_overall: float = 391.770606,
    M_style: float = 1.074548,
    H_style: float = 64.090513,
    divisor_style: float = 1380.429461,
    K_scale: float = 1.047128,
    initial_rating: float = 1500.0,
    mu: float = 1.35
) -> pd.DataFrame:
    """
    Computes chronological 3-Elo Hybrid ratings (Overall, Offensive, and Defensive)
    for every match in the dataset using optimal Fast Horizon parameters.

    Parameters:
        df (pd.DataFrame): Match dataframe containing date, home_team, away_team, home_score, away_score, tournament, neutral.
        K_base (float): Base K-factor.
        M_overall (float): Multiplier for competitive matches (Overall Elo).
        H_overall (float): Home advantage points (Overall Elo).
        divisor_overall (float): Logistic scaling divisor (Overall Elo).
        M_style (float): Multiplier for competitive matches (Style Elo).
        H_style (float): Home advantage points (Style Elo).
        divisor_style (float): Exponential goal scaling divisor (Style Elo).
        K_scale (float): Scaling factor for offensive/defensive K-factors.
        initial_rating (float): Baseline initial rating for new teams (default 1500.0).
        mu (float): Base expected goal rate per team.

    Returns:
        pd.DataFrame: Dataframe with added pre- and post-match ratings columns.
    """
    df_calc = df.copy()
    
    # Standardize date column and sort chronologically
    df_calc['date'] = pd.to_datetime(df_calc['date'])
    df_calc = df_calc.sort_values(by='date').reset_index(drop=True)
    
    # Initialize team rating dictionaries
    teams = set(df_calc['home_team']).union(set(df_calc['away_team']))
    r_overall: Dict[str, float] = {t: initial_rating for t in teams}
    r_off: Dict[str, float] = {t: initial_rating for t in teams}
    r_def: Dict[str, float] = {t: initial_rating for t in teams}

    # Lists to store pre-match and post-match ratings
    pre_elo_h, pre_elo_a = [], []
    pre_off_h, pre_off_a = [], []
    pre_def_h, pre_def_a = [], []

    post_elo_h, post_elo_a = [], []
    post_off_h, post_off_a = [], []
    post_def_h, post_def_a = [], []

    print(f"Calculating 3-Elo Hybrid ratings for {len(df_calc)} matches across {len(teams)} national teams...")

    for row in df_calc.itertuples():
        home, away = row.home_team, row.away_team
        gh, ga = float(row.home_score), float(row.away_score)
        neutral = int(row.neutral) if hasattr(row, 'neutral') else 0
        is_comp = (row.tournament != 'Friendly') if hasattr(row, 'tournament') else True

        # Pre-match ratings
        re_h, re_a = r_overall[home], r_overall[away]
        ro_h, ro_a = r_off[home], r_off[away]
        rd_h, rd_a = r_def[home], r_def[away]

        pre_elo_h.append(re_h); pre_elo_a.append(re_a)
        pre_off_h.append(ro_h); pre_off_a.append(ro_a)
        pre_def_h.append(rd_h); pre_def_a.append(rd_a)

        # Home advantage adjustments
        h_adv_overall = H_overall if neutral == 0 else 0.0
        h_adv_style = H_style if neutral == 0 else 0.0

        # --- 1. Overall Elo Calculation ---
        exp_overall = (re_a - (re_h + h_adv_overall)) / divisor_overall
        exp_overall = max(-100.0, min(100.0, exp_overall))
        we_h = 1.0 / (1.0 + 10.0 ** exp_overall)
        we_a = 1.0 - we_h

        # Match outcome score (1.0 = Win, 0.5 = Draw, 0.0 = Loss)
        s_h = 1.0 if gh > ga else (0.0 if gh < ga else 0.5)
        s_a = 1.0 - s_h

        k_overall = K_base * M_overall if is_comp else K_base
        r_overall[home] += k_overall * (s_h - we_h)
        r_overall[away] += k_overall * (s_a - we_a)

        # --- 2. Offensive & Defensive Style Elo Calculation ---
        exp_h = (ro_h - rd_a + h_adv_style) / divisor_style
        exp_h = max(-100.0, min(100.0, exp_h))
        exp_g_h = mu * (10.0 ** exp_h)

        exp_a = (ro_a - (rd_h + h_adv_style)) / divisor_style
        exp_a = max(-100.0, min(100.0, exp_a))
        exp_g_a = mu * (10.0 ** exp_a)

        k_style = K_base * M_style if is_comp else K_base
        k_off = k_style * K_scale
        k_def = k_style * K_scale

        r_off[home] += k_off * (gh - exp_g_h)
        r_def[away] += k_def * (exp_g_h - gh)
        r_off[away] += k_off * (ga - exp_g_a)
        r_def[home] += k_def * (exp_g_a - ga)

        # Post-match ratings
        post_elo_h.append(r_overall[home]); post_elo_a.append(r_overall[away])
        post_off_h.append(r_off[home]); post_off_a.append(r_off[away])
        post_def_h.append(r_def[home]); post_def_a.append(r_def[away])

    # Assign pre-match ratings columns
    df_calc['pre_elo_home'] = pre_elo_h
    df_calc['pre_elo_away'] = pre_elo_a
    df_calc['pre_elo_off_home'] = pre_off_h
    df_calc['pre_elo_off_away'] = pre_off_a
    df_calc['pre_elo_def_home'] = pre_def_h
    df_calc['pre_elo_def_away'] = pre_def_a

    # Assign post-match ratings columns
    df_calc['post_elo_home'] = post_elo_h
    df_calc['post_elo_away'] = post_elo_a
    df_calc['post_elo_off_home'] = post_off_h
    df_calc['post_elo_off_away'] = post_off_a
    df_calc['post_elo_def_home'] = post_def_h
    df_calc['post_elo_def_away'] = post_def_a

    return df_calc


def main():
    """
    Main entry point for command-line execution.
    Handles CLI parameters for input and output CSV paths.
    """
    print("=" * 80)
    print(" 3-Elo Hybrid Rating Calculator for International Football")
    print(" Copyright (C) 2026 César Rennó-Costa (GPLv3 License)")
    print("=" * 80)

    input_file = None
    output_file = None

    # Parse command line arguments
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
        
    if len(sys.argv) > 2:
        output_file = sys.argv[2]

    # Determine input dataset source
    if input_file is None:
        print("\nNo input CSV provided. Checking ./data folder for dataset...")
        input_file = download_kaggle_dataset()
    else:
        if not os.path.exists(input_file):
            print(f"Error: Input file '{input_file}' not found.")
            sys.exit(1)

    if output_file is None:
        filename = os.path.basename(input_file)
        base, ext = os.path.splitext(filename)
        output_file = os.path.join("data", f"{base}_3elo{ext if ext else '.csv'}")

    # Ensure output directory exists
    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    print(f"\nInput file:  {os.path.abspath(input_file)}")
    print(f"Output file: {os.path.abspath(output_file)}")

    # Load dataset
    print("\nLoading dataset...")
    df = pd.read_csv(input_file)
    print(f"Loaded {len(df)} matches.")

    # Compute ratings
    df_rated = compute_3elo_hybrid_ratings(df)

    # Save output CSV
    df_rated.to_csv(output_file, index=False)
    print("\n" + "=" * 80)
    print("SUCCESS: 3-Elo Hybrid ratings dataset generated and saved to:")
    print(f"  -> {os.path.abspath(output_file)}")
    print("=" * 80)


if __name__ == "__main__":
    main()
