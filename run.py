"""
run.py — MLOps Signal Pipeline
================================
Batch job that computes a rolling-mean crossover signal on OHLCV data.

Usage
-----
python run.py --input data.csv --config config.yaml \
              --output metrics.json --log-file run.log [--dry-run] [--log-level DEBUG]

Exit codes
----------
0  success
1  known error  (bad input, bad config, missing file …)
2  unexpected error
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import yaml

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

__version__            = "1.0.0"
REQUIRED_CONFIG_FIELDS = {"seed", "window", "version"}


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="MLOps batch job: rolling-mean signal pipeline for OHLCV data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input",     required=True,  help="Path to input OHLCV CSV file")
    parser.add_argument("--config",    required=True,  help="Path to YAML config file")
    parser.add_argument("--output",    required=True,  help="Path for output metrics JSON")
    parser.add_argument("--log-file",  required=True,  help="Path for structured log file")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config + data without writing metrics or signals",
    )
    return parser.parse_args(argv)


# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(log_file: str, level: str = "INFO") -> logging.Logger:
    """Configure a named logger that writes to both file and stdout."""
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)           # capture everything at root

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )

    # File handler — always DEBUG so the log file is maximally informative
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler — user-configurable level (stdout only)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(getattr(logging, level))
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ─────────────────────────────────────────────────────────────────────────────
# Timer context manager
# ─────────────────────────────────────────────────────────────────────────────

@contextlib.contextmanager
def _timer(label: str, logger: logging.Logger):
    """Context manager that logs elapsed time for any code block."""
    t0 = time.perf_counter()
    logger.debug(f"[START] {label}")
    yield
    elapsed_ms = (time.perf_counter() - t0) * 1000
    logger.debug(f"[END]   {label} — {elapsed_ms:.1f} ms")


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

def load_config(config_path: str, logger: logging.Logger) -> dict[str, Any]:
    """Load, parse, and strictly validate the YAML config file."""
    logger.info(f"Loading config: {config_path}")

    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path!r}")

    with open(config_path, encoding="utf-8") as fh:
        try:
            cfg: Any = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise ValueError(f"Malformed YAML in config: {exc}") from exc

    if not isinstance(cfg, dict):
        raise ValueError("Config must be a YAML mapping (key: value pairs).")

    missing = REQUIRED_CONFIG_FIELDS - set(cfg)
    if missing:
        raise ValueError(f"Config missing required field(s): {sorted(missing)}")

    # --- type checks ---
    if not isinstance(cfg["seed"], int):
        raise ValueError(
            f"'seed' must be int, got {type(cfg['seed']).__name__}: {cfg['seed']!r}"
        )
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(
            f"'window' must be a positive int, got: {cfg['window']!r}"
        )
    if not isinstance(cfg["version"], str) or not cfg["version"].strip():
        raise ValueError(
            f"'version' must be a non-empty string, got: {cfg['version']!r}"
        )

    logger.info(
        f"Config OK — version={cfg['version']!r}, seed={cfg['seed']}, window={cfg['window']}"
    )
    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# Data loading + validation
# ─────────────────────────────────────────────────────────────────────────────

def load_and_validate_data(
    input_path: str, logger: logging.Logger
) -> pd.DataFrame:
    """Load the CSV, validate structure, and coerce the close column to float."""
    logger.info(f"Loading dataset: {input_path}")

    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input CSV not found: {input_path!r}")

    if os.path.getsize(input_path) == 0:
        raise ValueError("Input CSV is empty (0 bytes).")

    with _timer("CSV read", logger):
        try:
            df = pd.read_csv(input_path)
        except Exception as exc:
            raise ValueError(f"Cannot parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV has no data rows.")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. "
            f"Available columns: {df.columns.tolist()}"
        )

    # Coerce close to numeric; warn + drop non-numeric rows
    original_n = len(df)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    dropped = int(df["close"].isna().sum())
    if dropped == original_n:
        raise ValueError("Column 'close' contains no valid numeric values.")
    if dropped:
        logger.warning(f"Dropped {dropped} row(s) with non-numeric 'close' values.")
        df = df.dropna(subset=["close"]).reset_index(drop=True)

    n = len(df)
    c = df["close"]
    logger.info(
        f"Dataset loaded — {n:,} rows | "
        f"close: min={c.min():.4f}, max={c.max():.4f}, "
        f"mean={c.mean():.4f}, std={c.std():.4f}"
    )
    logger.debug(f"Columns present: {df.columns.tolist()}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline steps
# ─────────────────────────────────────────────────────────────────────────────

def compute_rolling_mean(
    series: pd.Series, window: int, logger: logging.Logger
) -> pd.Series:
    """
    Rolling mean with min_periods=window.

    NaN strategy (documented):
        The first (window - 1) rows lack enough history to form a complete
        window. They are assigned NaN and excluded from downstream signal
        computation — no forward-fill, no zero-fill, no data leakage.
    """
    with _timer(f"rolling_mean(window={window})", logger):
        rm = series.rolling(window=window, min_periods=window).mean()

    warm_up = window - 1
    logger.info(
        f"Rolling mean computed — window={window}, "
        f"warm-up rows excluded={warm_up}, valid rows={rm.notna().sum():,}"
    )
    return rm


def compute_signal(
    close: pd.Series, rolling_mean: pd.Series, logger: logging.Logger
) -> pd.Series:
    """
    Binary crossover signal (vectorised NumPy operation):
        signal[i] = 1  if close[i] > rolling_mean[i]
                  = 0  otherwise
        signal[i] = NaN for warm-up rows (rolling_mean is NaN)
    """
    with _timer("signal generation", logger):
        valid = rolling_mean.notna()
        signal = np.where(
            valid,
            (close > rolling_mean).astype(np.int8),
            np.nan,
        )
        signal_series = pd.Series(signal, index=close.index, dtype="float64")

    ones  = int(np.nansum(signal))
    zeros = int(valid.sum()) - ones
    logger.info(
        f"Signal generated — 1s={ones:,}, 0s={zeros:,}, "
        f"signal_rate={ones / valid.sum():.4f}"
    )
    return signal_series


# ─────────────────────────────────────────────────────────────────────────────
# Output helpers
# ─────────────────────────────────────────────────────────────────────────────

def write_metrics(path: str, payload: dict[str, Any], logger: logging.Logger) -> None:
    """Serialize metrics dict to JSON. Always called — even on error."""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        logger.info(f"Metrics written → {path}")
    except OSError as exc:
        logger.error(f"Could not write metrics file: {exc}")


def _log_metrics_summary(metrics: dict[str, Any], logger: logging.Logger) -> None:
    sep = "─" * 60
    logger.info(sep)
    logger.info("METRICS SUMMARY")
    for k, v in metrics.items():
        logger.info(f"  {k:<20}: {v}")
    logger.info(sep)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline orchestrator
# ─────────────────────────────────────────────────────────────────────────────

class Pipeline:
    """
    Encapsulates the full job lifecycle so every step is individually
    testable and the main() function stays clean.
    """

    def __init__(self, args: argparse.Namespace, logger: logging.Logger) -> None:
        self.args   = args
        self.logger = logger
        self.version = "unknown"   # populated after config loads

    # ------------------------------------------------------------------
    def run(self) -> int:
        """Execute all pipeline steps. Returns OS exit code."""
        wall_t0  = time.perf_counter()
        job_ts   = datetime.now(timezone.utc).isoformat()

        log = self.logger
        log.info("=" * 60)
        log.info(f"MLOps Pipeline v{__version__} started at {job_ts}")
        log.info(
            f"Args — input={self.args.input!r}  config={self.args.config!r}  "
            f"output={self.args.output!r}  log-file={self.args.log_file!r}"
        )
        if self.args.dry_run:
            log.info("*** DRY-RUN MODE — nothing will be written ***")
        log.info("=" * 60)

        try:
            # ── 1. Config ────────────────────────────────────────────
            cfg           = load_config(self.args.config, log)
            self.version  = cfg["version"]
            seed, window  = cfg["seed"], cfg["window"]

            # ── 2. Seed ──────────────────────────────────────────────
            np.random.seed(seed)
            log.info(f"Random seed set → {seed}")

            # ── 3. Data ──────────────────────────────────────────────
            df = load_and_validate_data(self.args.input, log)

            if self.args.dry_run:
                log.info("Dry-run complete — config and data are valid.")
                return 0

            # ── 4. Rolling mean ──────────────────────────────────────
            df["rolling_mean"] = compute_rolling_mean(df["close"], window, log)

            # ── 5. Signal ────────────────────────────────────────────
            df["signal"] = compute_signal(df["close"], df["rolling_mean"], log)

            # ── 6. Metrics ───────────────────────────────────────────
            valid_sig      = df["signal"].dropna()
            rows_processed = len(valid_sig)
            signal_rate    = float(round(float(valid_sig.mean()), 4))
            latency_ms     = int((time.perf_counter() - wall_t0) * 1000)

            metrics: dict[str, Any] = {
                "version":        self.version,
                "rows_processed": rows_processed,
                "metric":         "signal_rate",
                "value":          signal_rate,
                "latency_ms":     latency_ms,
                "seed":           seed,
                "status":         "success",
            }
            _log_metrics_summary(metrics, log)
            write_metrics(self.args.output, metrics, log)

            # Print JSON to stdout (Docker requirement)
            print(json.dumps(metrics, indent=2))

            log.info(f"Job finished OK at {datetime.now(timezone.utc).isoformat()}")
            log.info("=" * 60)
            return 0

        except (FileNotFoundError, ValueError) as exc:
            return self._handle_error(str(exc), exit_code=1)

        except Exception as exc:
            self.logger.exception(f"Unexpected error: {exc}")
            return self._handle_error(f"Unexpected error: {exc}", exit_code=2)

    # ------------------------------------------------------------------
    def _handle_error(self, message: str, exit_code: int) -> int:
        log = self.logger
        log.error(f"Pipeline error: {message}")
        payload: dict[str, Any] = {
            "version":       self.version,
            "status":        "error",
            "error_message": message,
        }
        if not self.args.dry_run:
            write_metrics(self.args.output, payload, log)
        print(json.dumps(payload, indent=2), file=sys.stderr)
        log.info(
            f"Job finished with ERROR (exit {exit_code}) "
            f"at {datetime.now(timezone.utc).isoformat()}"
        )
        return exit_code


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    args   = parse_args(argv)
    logger = setup_logging(args.log_file, args.log_level)
    code   = Pipeline(args, logger).run()
    sys.exit(code)


if __name__ == "__main__":
    main()
