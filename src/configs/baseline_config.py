"""
==========================================================
Baseline Configuration

Cervical Cancer VIA Scoring Framework

==========================================================
"""

from pathlib import Path

# ==========================================================
# Project Root
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ==========================================================
# Experiment
# ==========================================================

EXPERIMENT_NAME = "EXP001_Baseline"

EXPERIMENT_DIR = PROJECT_ROOT / "experiments" / EXPERIMENT_NAME

# ==========================================================
# Dataset
# ==========================================================

IMAGE_SIZE = 512

NUM_CLASSES = 3

NUM_WORKERS = 4

PIN_MEMORY = True

# ==========================================================
# DataLoader
# ==========================================================

BATCH_SIZE = 8

SHUFFLE = True

DROP_LAST = False

# ==========================================================
# Model
# ==========================================================

BACKBONE = "EfficientNet_B4"

FEATURE_DIM = 1792

PROJECTION_DIM = 1024

DROPOUT = 0.30

FREEZE_ENCODER = True

# ==========================================================
# Optimizer
# ==========================================================

OPTIMIZER = "AdamW"

LEARNING_RATE = 1e-3

WEIGHT_DECAY = 1e-4

# ==========================================================
# Scheduler
# ==========================================================

SCHEDULER = "ReduceLROnPlateau"

LR_FACTOR = 0.5

LR_PATIENCE = 5

MIN_LR = 1e-6

# ==========================================================
# Training
# ==========================================================

EPOCHS = 100

MIXED_PRECISION = True

GRADIENT_CLIP = 1.0

DEVICE = "cuda"

SEED = 42

# ==========================================================
# Early Stopping
# ==========================================================

EARLY_STOPPING_PATIENCE = 10

MIN_DELTA = 0.0

# ==========================================================
# Saving
# ==========================================================

SAVE_BEST_ONLY = True

SAVE_METRICS = True

SAVE_PREDICTIONS = True

SAVE_REPORT = True

SAVE_PLOTS = True

# ==========================================================
# Project Folders
# ==========================================================

DATA_DIR = PROJECT_ROOT / "dataset"

RAW_IMAGE_DIR = DATA_DIR / "images"

PROCESSED_DIR = DATA_DIR / "processed"

METADATA_FILE = DATA_DIR / "metadata.csv"

SRC_DIR = PROJECT_ROOT / "src"

NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

DOCS_DIR = PROJECT_ROOT / "docs"

TEST_DIR = PROJECT_ROOT / "tests"

# ==========================================================
# Folder Structure
# ==========================================================

CHECKPOINT_DIR = EXPERIMENT_DIR / "checkpoints"

PREDICTION_DIR = EXPERIMENT_DIR / "predictions"

METRIC_DIR = EXPERIMENT_DIR / "metrics"

PLOT_DIR = EXPERIMENT_DIR / "plots"

REPORT_DIR = EXPERIMENT_DIR / "reports"

LOG_DIR = EXPERIMENT_DIR / "logs"

# ==========================================================
# Plotting
# ==========================================================

FIGURE_SIZE = (10, 6)

FIGURE_DPI = 300

SAVE_FIGURES = True

SHOW_FIGURES = False

PLOT_FORMAT = "png"

GRID_ALPHA = 0.30

BAR_ALPHA = 0.85

LINE_WIDTH = 2
# ==========================================================
# Confidence
# ==========================================================

CONFIDENCE_THRESHOLD = 0.80

# ==========================================================
# Clinical Tasks
# ==========================================================

TASKS = [

    "acetowhite",

    "lesion_margin",

    "lesion_size",

    "scj",

    "surface_lesion",

    "contact_bleeding"

]

# ==========================================================
# Classes
# ==========================================================

CLASS_NAMES = {

    "acetowhite": [

        "None",

        "Faint",

        "Dense"

    ],

    "lesion_margin": [

        "Diffuse",

        "Irregular",

        "Sharp"

    ],

    "lesion_size": [

        "1 Quadrant",

        "1-2 Quadrants",

        "3+ Quadrants"

    ],

    "scj": [

        "Far",

        "Near",

        "Touching"

    ],

    "surface_lesion": [

        "Flat",

        "Uneven",

        "Nodular"

    ],

    "contact_bleeding": [

        "None",

        "Minor",

        "Definite"

    ]

}

# ==========================================================
# Reproducibility
# ==========================================================

BENCHMARK = True

DETERMINISTIC = False

# ==========================================================
# Metrics
# ==========================================================

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "mae",
    "sensitivity",
    "specificity"
]

