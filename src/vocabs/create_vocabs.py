import json
from pathlib import Path

import pandas as pd

from data_pipeline.constants import (
    CAT_COLS,
    MIN_FREQ_FRAC,
    MISSING_TOKEN,
    OOV_ID,
    RAW_DATA_PATH,
    VOCABS_PATH,
)

Vocab = dict[str, int]


def load_df_by_split(
    raw_data_path: Path,
    split: str,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split: {split!r}")

    df = pd.read_parquet(
        raw_data_path,
        columns=columns,
        filters=[("split", "==", split)],
    )
    return df.reset_index(drop=True)


def build_vocab(series: pd.Series, min_freq: float) -> Vocab:
    """Map each frequent-enough category to an id, most frequent first.

    min_freq < 1 is a share of rows (e.g. 3.5e-5); min_freq >= 1 is an absolute count.
    Ids start at OOV_ID + 1. Missing values are counted as MISSING_TOKEN, so they
    get their own id only when they are frequent enough, like any other value.
    """
    if min_freq <= 0:
        raise ValueError(f"min_freq must be > 0, got {min_freq}")

    normalize = min_freq < 1
    freqs = series.fillna(MISSING_TOKEN).value_counts(normalize=normalize)
    freqs = freqs[freqs >= min_freq]

    # Sort by frequency desc, then by value, so ties get the same ids on every run.
    ordered = sorted(freqs.items(), key=lambda kv: (-kv[1], kv[0]))
    return {value: idx for idx, (value, _) in enumerate(ordered, start=OOV_ID + 1)}


def build_vocabs(df: pd.DataFrame, cat_cols: list[str], min_freq: float) -> dict[str, Vocab]:
    vocabs = {}
    for col in cat_cols:
        vocabs[col] = build_vocab(df[col], min_freq)
        n_unique = df[col].nunique(dropna=False)
        print(f"{col}: kept {len(vocabs[col]):,} of {n_unique:,} values")
    return vocabs


def save_vocabs(vocabs: dict[str, Vocab], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(vocabs, f, indent=2)  # dicts keep insertion order -> frequency order in the file
    print(f"Saved vocabs to {path}")


def main() -> None:
    train_df = load_df_by_split(RAW_DATA_PATH, "train", columns=CAT_COLS)
    vocabs = build_vocabs(train_df, CAT_COLS, MIN_FREQ_FRAC)
    save_vocabs(vocabs, VOCABS_PATH)


if __name__ == "__main__":
    main()
