from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
RAW_DIR = DATASET_DIR / "raw"
PROCESSED_DIR = DATASET_DIR / "processed"
SPLITS_FILE = DATASET_DIR / "splits.json"
LABELS_FILE = DATASET_DIR / "labels.txt"

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

IMG_SIZE = (128, 128)
USE_GRAYSCALE = True
APPLY_DENOISE = True
APPLY_THRESHOLD = False

TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

RANDOM_SEED = 42
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
