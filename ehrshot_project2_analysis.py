# %%
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "project2"

# Verified OMOP SNOMED Condition Concept IDs from data/concept.csv
DIABETES_IDS = {
    "201826",  # Type 2 diabetes mellitus
    "4193704",  # Type 2 diabetes mellitus without complication
}

TARGET_IDS = {
    "46271022",  # Chronic kidney disease
    "443614",  # Chronic kidney disease stage 1
    "443601",  # Chronic kidney disease stage 2
    "443597",  # Chronic kidney disease stage 3
    "45763854",  # Chronic kidney disease stage 3A
    "45763855",  # Chronic kidney disease stage 3B
    "443612",  # Chronic kidney disease stage 4
    "443611",  # Chronic kidney disease stage 5
    "43531578",  # Chronic kidney disease due to type 2 diabetes mellitus
    "44782429",  # Chronic kidney disease due to hypertension
    "44782690",  # Chronic kidney disease stage 5 due to hypertension
    "44784621",  # Hypertensive heart and chronic kidney disease
    "44782728",  # Hypertensive heart AND chronic kidney disease with congestive heart failure
    "43021852",  # Malignant hypertensive chronic kidney disease
}

# Exclude target concepts plus closely related renal/diabetic-renal codes from features
EXCLUDE_FROM_FEATURES = TARGET_IDS | {
    "45768812",  # Anemia in chronic kidney disease
    "443731",  # Renal disorder due to type 2 diabetes mellitus
    "192279",  # Disorder of kidney due to diabetes mellitus
    "200687",  # Renal disorder due to type 1 diabetes mellitus
    "198124",  # Kidney disease
    "0",  # Unmapped placeholder concept ID identified in Project 1
}

assert DIABETES_IDS, "Set DIABETES_IDS after reviewing the concept vocabulary."
assert TARGET_IDS, "Set TARGET_IDS after reviewing the concept vocabulary."

EXCLUDE_FROM_FEATURES |= TARGET_IDS
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from project2 import main as run_project2

cli_args = [
    "project2.py",
    "--data-dir",
    str(DATA_DIR),
    "--output-dir",
    str(OUTPUT_DIR),
    "--diabetes-ids",
    ",".join(sorted(DIABETES_IDS)),
    "--target-ids",
    ",".join(sorted(TARGET_IDS)),
    "--exclude-from-features",
    ",".join(sorted(EXCLUDE_FROM_FEATURES)),
    "--seeds",
    "42,43,44",
    "--device",
    "cpu",
]

old_argv = sys.argv
try:
    sys.argv = cli_args
    run_project2()
finally:
    sys.argv = old_argv


# %%
import matplotlib.pyplot as plt
import pandas as pd

runs = pd.read_csv(OUTPUT_DIR / "model_runs.csv")
predictions = pd.read_csv(OUTPUT_DIR / "test_predictions.csv")

print(
    runs.groupby("model")[["auprc", "auroc", "precision", "recall", "f1"]].agg(
        ["mean", "std"]
    )
)

runs.groupby("model")["auprc"].mean().sort_values().plot.bar(
    ylabel="Test AUPRC",
    title="Test AUPRC across seeds",
)
plt.tight_layout()
plt.show()
