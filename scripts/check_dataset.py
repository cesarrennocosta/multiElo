import os
import sys
from kaggle.api.kaggle_api_extended import KaggleApi

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_SLUG = "martj42/international-football-results-from-1872-to-2017"
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "data"))
TIMESTAMP_FILE = os.path.join(DATA_DIR, "dataset_last_updated.txt")

# Ensure target data directory exists
os.makedirs(DATA_DIR, exist_ok=True)

# Initialize Kaggle API
api = KaggleApi()
api.authenticate()

# Search specifically for this dataset slug to get its metadata object
datasets = api.dataset_list(search=DATASET_SLUG)

# Find the exact dataset match
dataset_info = None
for ds in datasets:
    if ds.ref == DATASET_SLUG:
        dataset_info = ds
        break

if not dataset_info:
    print(f"Error: Dataset {DATASET_SLUG} not found.")
    sys.exit(1)

current_updated_time = str(dataset_info.last_updated)
print(f"Current Kaggle dataset lastUpdated: {current_updated_time}")

# Read previous updated timestamp if it exists
previous_updated_time = ""
if os.path.exists(TIMESTAMP_FILE):
    with open(TIMESTAMP_FILE, "r") as f:
        previous_updated_time = f.read().strip()

# Compare timestamps
if current_updated_time != previous_updated_time:
    print("New update detected on Kaggle! Downloading latest files...")

    # Download and extract the latest dataset files into DATA_DIR
    api.dataset_download_files(DATASET_SLUG, path=DATA_DIR, unzip=True)
    print(f"Successfully downloaded and extracted files to '{DATA_DIR}'.")

    # --- YOUR PROCESSING CODE HERE ---
    # Put your main data pipeline logic here
    # ---------------------------------

    # Save the new timestamp
    with open(TIMESTAMP_FILE, "w") as f:
        f.write(current_updated_time)

    # Set an output variable for GitHub Actions steps if running in CI
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a") as gh_out:
            gh_out.write("updated=true\n")
else:
    print("No dataset updates detected.")
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a") as gh_out:
            gh_out.write("updated=false\n")