import os
import sys
import json

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_SLUG = "martj42/international-football-results-from-1872-to-2017"
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "data"))
TIMESTAMP_FILE = os.path.join(DATA_DIR, "dataset_last_updated.txt")

# Ensure target data directory exists
os.makedirs(DATA_DIR, exist_ok=True)


def setup_kaggle_credentials():
    """
    Sets up Kaggle API credentials from environment variables if kaggle.json is not present.
    Supports KAGGLE_API_TOKEN (JSON string or username:key) and KAGGLE_USERNAME / KAGGLE_KEY.
    """
    kaggle_dir = os.path.expanduser("~/.config/kaggle")
    kaggle_json_path = os.path.join(kaggle_dir, "kaggle.json")
    alt_kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")

    if os.path.exists(kaggle_json_path) or os.path.exists(alt_kaggle_json):
        return

    api_token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    username = os.environ.get("KAGGLE_USERNAME", "").strip()
    key = os.environ.get("KAGGLE_KEY", "").strip()

    os.makedirs(kaggle_dir, exist_ok=True)

    if api_token:
        try:
            # Check if KAGGLE_API_TOKEN is a JSON string
            token_data = json.loads(api_token)
            with open(kaggle_json_path, "w") as f:
                json.dump(token_data, f)
            os.chmod(kaggle_json_path, 0o600)
            print("Successfully created kaggle.json from KAGGLE_API_TOKEN JSON.")
            return
        except json.JSONDecodeError:
            if ":" in api_token:
                u, k = api_token.split(":", 1)
                os.environ["KAGGLE_USERNAME"] = u.strip()
                os.environ["KAGGLE_KEY"] = k.strip()
                token_data = {"username": u.strip(), "key": k.strip()}
                with open(kaggle_json_path, "w") as f:
                    json.dump(token_data, f)
                os.chmod(kaggle_json_path, 0o600)
                print("Successfully created kaggle.json from KAGGLE_API_TOKEN (username:key).")
                return

    if username and key:
        token_data = {"username": username, "key": key}
        with open(kaggle_json_path, "w") as f:
            json.dump(token_data, f)
        os.chmod(kaggle_json_path, 0o600)
        print("Successfully created kaggle.json from KAGGLE_USERNAME and KAGGLE_KEY.")
        return


# Run credential setup before importing Kaggle API module
setup_kaggle_credentials()

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
except Exception as e:
    print(f"Error: Kaggle authentication failed ({e}).")
    print("Please set KAGGLE_API_TOKEN (or KAGGLE_USERNAME and KAGGLE_KEY) in repository secrets.")
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a") as gh_out:
            gh_out.write("updated=false\n")
    sys.exit(0)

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