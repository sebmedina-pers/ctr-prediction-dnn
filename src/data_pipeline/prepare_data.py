import pandas as pd

from data_pipeline.constants import OUTPUT_DIR, RAW_DATA_PATH, SAMPLE_N, TRAIN_PATH
from data_pipeline.data_utils import load_dataset, add_train_val_test_split


def main() -> None:
    df = load_dataset(train_path=TRAIN_PATH, n_rows=SAMPLE_N)
    df = add_train_val_test_split(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RAW_DATA_PATH, index=False)
    print(f"Saved {len(df):,} rows to {RAW_DATA_PATH}")

    # Sanity check: what we read back is exactly what we wrote
    pd.testing.assert_frame_equal(pd.read_parquet(RAW_DATA_PATH), df)


if __name__ == "__main__":
    main()