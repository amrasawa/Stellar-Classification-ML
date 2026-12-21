from pathlib import Path
# PROJECT DIRECTORIES

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

MODELS_DIR = BASE_DIR / "models"

RESULTS_DIR = BASE_DIR / "results"

FIGURES_DIR = RESULTS_DIR / "figures"

TABLES_DIR = RESULTS_DIR / "tables"

# DATASET CONFIGURATION

DATA_FILE = DATA_DIR / "star_classification.csv"

TARGET_COLUMN = "class"

ID_COLUMN = "obj_ID"

# EXPERIMENT CONFIGURATION

RANDOM_STATE = 42

TEST_SIZE = 0.20 #reserve 20% for testing

N_SPLITS = 5 # cross validation

SCORING = "f1_macro"

#feature configuration

PHOTOMETRIC_FEATURES = ["u", "g", "r", "i", "z"]

SPECTROSCOPIC_FEATURES = ["redshift"]

FEATURES = PHOTOMETRIC_FEATURES + SPECTROSCOPIC_FEATURES

INVALID_MAGNITUDE = -9999

# ==========================================
# VISUALIZATION CONFIGURATION
# ==========================================

CLASS_ORDER = ["GALAXY", "STAR", "QSO"]

CLASS_COLORS = {
    "GALAXY": "#4361EE",
    "STAR": "#F4A261",
    "QSO": "#2A9D8F"
}

FIGURE_DPI = 300

# Feature distribution settings

HISTOGRAM_BINS = 50

FEATURE_COLORS = {
    "u": "#8B5CF6",
    "g": "#2A9D8F",
    "r": "#E76F51",
    "i": "#4361EE",
    "z": "#D977A8",
    "redshift": "#64748B"
}

FEATURE_LABELS = {
    "u": "u-band Magnitude",
    "g": "g-band Magnitude",
    "r": "r-band Magnitude",
    "i": "i-band Magnitude",
    "z": "z-band Magnitude",
    "redshift": "Redshift"
}