from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]  # src/data_pipeline/constants.py -> repo root
DATA_DIR = PROJECT_ROOT / "criteo_advertising_dataset"
TRAIN_PATH = DATA_DIR / "train.txt"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "data_pipeline"
LR_PREDS_PATH = PROJECT_ROOT / "outputs" / "lr_baseline_predictions.csv.gz"
RAW_DATA_PATH = OUTPUT_DIR / "raw_with_split.parquet"
VOCABS_DIR = PROJECT_ROOT / "outputs" / "vocabs"
VOCABS_PATH = VOCABS_DIR / "vocabs.json"


SAMPLE_N = 1_000_000  # first N rows of train.txt (same as LR baseline)
RANDOM_SEED = 42  # weight init, batch shuffling, dropout


LABEL_COL = "label"
NUMERIC_COLS: list[str] = [f"I{i}" for i in range(1, 14)]  # I1..I13
CAT_COLS: list[str] = [f"C{i}" for i in range(1, 27)]  # C1..C26
COLUMNS: list[str] = [LABEL_COL, *NUMERIC_COLS, *CAT_COLS]  # file column order


TRAIN_FRAC = 0.80
VAL_FRAC = 0.10  # test gets the rest


CLIP_UPPER_Q = 0.999  # upper clip quantile for numeric features
MIN_FREQ_FRAC = 3.5e-5  # share of train rows a category needs to get its own id; rarer -> OOV_ID
OOV_ID = 0  # reserved for rare and unseen categories; real ids start at 1
MISSING_TOKEN = "__MISSING__"
OOV_TOKEN = "__OTHER__"