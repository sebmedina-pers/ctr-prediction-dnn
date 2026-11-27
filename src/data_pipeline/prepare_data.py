from data_pipeline.constants import TRAIN_PATH, SAMPLE_N
from data_pipeline.data_utils import load_dataset, add_train_val_test_split


def main() -> None:
    df = load_dataset(train_path=TRAIN_PATH, n_rows=SAMPLE_N)
    df = add_train_val_test_split(df)


if __name__ == "__main__":
    main()