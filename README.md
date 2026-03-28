# MLOps Signal Pipeline

A minimal, production-ready MLOps batch job that demonstrates **reproducibility**, **observability**, and **deployment readiness** on OHLCV market data.

---

## Project Structure

```
ml_internship/
├── run.py            # Main pipeline script
├── config.yaml       # Job configuration (seed, window, version)
├── data.csv          # 10,000-row OHLCV input dataset
├── requirements.txt  # Python dependencies
├── Dockerfile        # Docker build configuration
├── README.md         # This file
├── metrics.json      # Sample output from a successful run
└── run.log           # Sample log from a successful run
```

---

## What It Does

| Step | Description |
|------|-------------|
| 1 | Loads & validates `config.yaml` (requires `seed`, `window`, `version`) |
| 2 | Sets `numpy.random.seed(seed)` for full reproducibility |
| 3 | Loads & validates `data.csv`, enforcing a valid `close` column |
| 4 | Computes rolling mean on `close` with the configured `window` |
| 5 | Generates binary signal: `1` if `close > rolling_mean`, else `0` |
| 6 | Writes `metrics.json` + structured `run.log` |

> **NaN handling**: The first `window - 1` rows produce NaN rolling-mean values and are **excluded** from signal computation. Only valid rows contribute to `rows_processed` and `signal_rate`.

---

## Local Run

### Prerequisites

- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the pipeline

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

The final metrics JSON is printed to stdout and also saved to `metrics.json`.

---

## Docker Build & Run

### Build the image

```bash
docker build -t mlops-task .
```

### Run the container

```bash
docker run --rm mlops-task
```

- **Exit code 0** → success  
- **Non-zero exit code** → failure (error details in `metrics.json` and stderr)

### Extract output files (optional)

If you want to copy `metrics.json` and `run.log` out of the container:

```bash
# Run with a named container so you can copy files
docker run --name mlops-run mlops-task
docker cp mlops-run:/app/metrics.json ./metrics.json
docker cp mlops-run:/app/run.log ./run.log
docker rm mlops-run
```

Or mount a volume so files are written directly to your host:

```bash
docker run --rm -v "$(pwd)/output:/app/output" mlops-task \
  python run.py --input data.csv --config config.yaml \
                --output output/metrics.json --log-file output/run.log
```

---

## Configuration (`config.yaml`)

| Key | Type | Description |
|-----|------|-------------|
| `seed` | int | NumPy random seed for reproducibility |
| `window` | int | Rolling-mean window size (rows) |
| `version` | str | Pipeline version tag included in metrics output |

```yaml
seed: 42
window: 5
version: "v1"
```

---

## Example `metrics.json` (success)

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.5076,
  "latency_ms": 34,
  "seed": 42,
  "status": "success"
}
```

> `rows_processed` = 10,000 total rows minus the first `window - 1` (= 4) warm-up rows that produce NaN rolling-mean values.

### Error output format

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

---

## Reproducibility Guarantee

Running the pipeline **multiple times** with the same `config.yaml` and `data.csv` will always produce **identical** `metrics.json` values because:

1. `numpy.random.seed(seed)` is set before any computation.
2. `data.csv` is a fixed, committed dataset.
3. All computations are deterministic (pandas rolling mean, boolean comparison).

---

## CLI Reference

```
python run.py --input <CSV> --config <YAML> --output <JSON> --log-file <LOG>

Options:
  --input      Path to OHLCV CSV input file (must have a 'close' column)
  --config     Path to YAML configuration file
  --output     Path for the output metrics JSON file
  --log-file   Path for the structured log file
```

---

## Validation & Error Handling

The pipeline handles and reports all of the following via structured `metrics.json` + logs:

| Scenario | Behaviour |
|----------|-----------|
| Missing input file | `FileNotFoundError` → error JSON, exit 1 |
| Empty CSV | `ValueError` → error JSON, exit 1 |
| Invalid CSV format | `ValueError` → error JSON, exit 1 |
| Missing `close` column | `ValueError` → error JSON, exit 1 |
| Missing config fields | `ValueError` → error JSON, exit 1 |
| Invalid config types | `ValueError` → error JSON, exit 1 |
| Non-numeric close values | Warning + rows dropped; continues if any valid rows remain |
| Unexpected exceptions | Logged with full traceback, error JSON, exit 1 |
