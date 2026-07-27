import os
import sys
from kaggle.api.kaggle_api_extended import KaggleApi

DATASET_SLUG = "martj42/international-football-results-from-1872-to-2017"
TIMESTAMP_FILE = "dataset_last_updated.txt"

# Initialize and authenticate Kaggle API
api = KaggleApi()
api.authenticate()

# Fetch dataset metadata
metadata = api.dataset_view(DATASET_SLUG)
current_updated_time = str(metadata.lastUpdated)

print(f"Current Kaggle dataset lastUpdated: {current_updated_time}")

# Read previous updated timestamp if present
previous_updated_time = ""
if os.path.exists(TIMESTAMP_FILE):
    with open(TIMESTAMP_FILE, "r") as f:
        previous_updated_time = f.read().strip()

# Compare timestamps
if current_updated_time != previous_updated_time:
    print("New update detected on Kaggle!")

    # --- YOUR PROCESSING CODE HERE ---
    # Put your main data processing / training pipeline here
    # ---------------------------------

    # Save the new timestamp
    with open(TIMESTAMP_FILE, "w") as f:
        f.write(current_updated_time)

    # Output signal for GitHub Actions
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a") as gh_out:
            gh_out.write("updated=true\n")
else:
    print("No dataset updates detected.")
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a") as gh_out:
            gh_out.write("updated=false\n")