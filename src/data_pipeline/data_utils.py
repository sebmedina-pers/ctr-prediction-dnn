import pandas as pd

from data_pipeline.constants import (
    NUMERIC_COLS,
    COLUMNS,
    TRAIN_FRAC,
    VAL_FRAC
)


def load_dataset(
    train_path: str,
    n_rows: int,
    num_cols: list = NUMERIC_COLS,
    cols: list = COLUMNS,
) -> pd.DataFrame:

    dtype = {'label': 'int8', **{c: 'float32' for c in num_cols}}

    df = pd.read_csv(
        train_path,
        sep='\t',
        header=None,
        names=cols,
        nrows=n_rows,
        dtype=dtype,
        low_memory=False,
    )
    # print(f"Dataframe shape: {df.shape}")
    # print(f"Dataframe sample:\n{df.head()}")

    return df


def add_train_val_test_split(df: pd.DataFrame) -> pd.DataFrame:
    N = len(df)
    n_train = int(TRAIN_FRAC * N)
    n_val = int(VAL_FRAC * N)
    n_test = N - n_train - n_val

    df['split'] = 'train'
    col = df.columns.get_loc("split")
    df.iloc[n_train : n_train + n_val, col] = "val"
    df.iloc[n_train + n_val :, col] = "test"
    print(df["split"].value_counts())

    print(f"Dataframe shape: {df.shape}")
    print(f"Dataframe sample:\n{df.head()}")
    return df