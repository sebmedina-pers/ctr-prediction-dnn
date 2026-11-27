# CTR Prediction (Criteo DAC)

Local, incremental ML project using the **Criteo Display Advertising Challenge (dac-v1)** dataset to prepare for a **Senior Data Scientist (ad-tech)** interview.

## Scope (incremental)

We will build this step-by-step (EDA → simple baselines → efficient preprocessing for high-cardinality categoricals → embeddings/DNNs → training/eval pipelines → ML-systems considerations).

**Important constraints:** the dataset is very large; avoid loading full files into memory or duplicating them.

## Dataset

The dataset lives in `criteo_advertising_dataset/` and is **ignored by Git**.

Schema (tab-separated):

- Train: `label` + `I1..I13` (integer) + `C1..C26` (categorical, hashed)
- Test: `I1..I13` + `C1..C26` (no label)

Missing values are represented as empty fields.

## Environment

We keep a local virtual environment at `.venv/` (also ignored by Git).

Once you have a working `python3` installed, create and populate the venv:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/pip install -r requirements.txt
```

Then install the project's own code under `src/` as an editable package, so notebooks and tests can import it (e.g. `from data_pipeline import ...`) without `sys.path` hacks:

```bash
./.venv/bin/pip install -e .
```

Editable means changes under `src/` take effect without reinstalling. In Jupyter, restart the kernel or use `%load_ext autoreload` + `%autoreload 2` to pick them up.

## Code quality

Dev tools (ruff, mypy, pytest) live in `requirements-dev.txt`, which also pulls in `requirements.txt`:

```bash
./.venv/bin/pip install -r requirements-dev.txt
```

Run these from the repo root (with the venv active, or prefix with `./.venv/bin/`):

```bash
ruff check .          # lint: unused/undefined imports, import order, likely bugs
ruff check . --fix    # auto-fix what's safe to fix
ruff format .         # format code in src/ and tests/ (notebooks are excluded)
mypy                  # type-check src/: every function needs typed inputs and output
pytest                # run tests
```

Config for all of these is in `pyproject.toml`. Notebooks get relaxed lint rules (long lines and imports in later cells are allowed).

## Repo layout

```text
ctr-prediction-dnn/
├── criteo_advertising_dataset/   # not tracked
├── notebooks/
├── outputs/                      # generated, not tracked
├── src/
│   └── data_pipeline/            # data preparation before the model
├── tests/
├── README.md
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

