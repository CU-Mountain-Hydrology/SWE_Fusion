"""
run/scheduled_run.py

Daily wrapper around run/main.py, launched by Windows Task Scheduler.

Automatically runs the model for the previous day, within the conda environment. On a fatal error, the main script is
retried using the checkpoint system managed in main.py. After cfg.max_retries failed attempts, it exits. If the same
error (same checkpoint & stderr response) is hit twice in a row, it exits early.
"""

import json
import logging
import os
import subprocess
import sys
import time
import threading
import argparse
from datetime import timedelta
from datetime import datetime as dt
from pathlib import Path

# Task Scheduler starts in System32 by default, set cwd to ...\SWE_Fusion
# This has to be derived from the current filepath here rather than set in the .env since we need
# to know what the project root is initially to even find the .env and import Config
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from config import Config
from run.utils import get_water_year
from vetting.parse_log import parse_log

def unique_log_path(log_dir: Path, date_str: str, version: str) -> Path:
    """
    Returns log_dir/run_{date_str}.log if it doesn't exist yet, otherwise run_{date_str}_2.log, _3.log, etc.
    TODO: docs
    """
    base = log_dir / f"run_{date_str}_{version}.log"
    if not base.exists():
        return base
    n = 2
    while (candidate := log_dir / f"run_{date_str}_{version}_{n}.log").exists():
        n += 1
    return candidate


def setup_logging(date_str: str, cfg: Config, version: str) -> logging.Logger:
    """
    TODO: docs
    """
    log_dir = Path(cfg.model_run_log_dir.format(water_year=get_water_year(int(date_str))))
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("scheduled_run")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    log_format = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(unique_log_path(log_dir, date_str, version), encoding="utf-8")
    fh.setFormatter(log_format)
    logger.addHandler(fh)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(log_format)
    logger.addHandler(ch)

    return logger


def checkpoint_file(date: int, cfg: Config, version: str) -> Path:
    ckpt_dir = Path(cfg.checkpoint_path.format(water_year=get_water_year(date)))
    return ckpt_dir / f"checkpoint_{date}_{version}.json"


def read_checkpoint(cp_path: Path):
    """
    Returns (completed_steps, last_updated), or (None, None) if missing/unreadable.
    On success main.py archives the file to completed/, so it's only expected to exist after a failed run.
    """
    if not cp_path.exists():
        return None, None
    try:
        with open(cp_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("completed_steps"), data.get("last_updated")
    except (json.JSONDecodeError, OSError):
        return None, None


def git_pull(logger: logging.Logger) -> bool:
    """
    Pull the latest code in PROJECT_ROOT before running. Returns True on success.
    A dirty working tree with throw an error which gets logged and treated as fatal.
    """
    cmd = ["git", "pull"]
    logger.info(f"Running: {' '.join(cmd)} (cwd={PROJECT_ROOT})")
    proc = subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        shell=True,
    )
    if proc.stdout:
        logger.info(f"git pull stdout:\n{proc.stdout.strip()}")
    if proc.stderr:
        logger.warning(f"git pull stderr:\n{proc.stderr.strip()}")
    if proc.returncode != 0:
        logger.error(f"git pull failed (exit {proc.returncode}); aborting run.")
        return False
    return True


def stderr_tail(stderr_text: str, n_lines: int) -> str:
    if not stderr_text:
        return ""
    return "\n".join(stderr_text.strip().splitlines()[-n_lines:])


def flag_stuck(date_str: str, reason: str, logger: logging.Logger, cfg: Config, version: str):
    """
    Write a STUCK marker and log CRITICAL.
    """
    logger.critical(f"PIPELINE STUCK for {date_str}: {reason}")
    log_dir = Path(cfg.model_run_log_dir.format(water_year=get_water_year(int(date_str))))
    (log_dir / f"STUCK_{date_str}_{version}.flag").write_text(reason, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-d", "--date",
        metavar="YYYYMMDD",
        help="Run date as YYYYMMDD. Defaults to yesterday.",
    )
    parser.add_argument(
        "-v", "--version",
        type=str,
        help="Version of the model to run: 'provisional, 'fsca_updated', 'final'"
    )
    parser.add_argument(
        "-r", "--restart",
        action="store_true",
        help="Ignore any existing checkpoints and run from the start.",
    )
    args = parser.parse_args()

    if args.date is not None:
        try:
            dt.strptime(args.date, "%Y%m%d")
        except ValueError:
            parser.error(f"invalid date '{args.date}': expected YYYYMMDD (e.g. 20261116)")

    return args


def run_once(date_str: str, version: str, logger: logging.Logger, extra_args: list[str] | None = None):
    """
    Runs main.py once as a module from PROJECT_ROOT. Returns (returncode, stderr_text).
    Uses subprocess rather than direct import so that this script continues running even if main hard crashes (eg. OOM)
    """
    env_prefix = Path(sys.executable).parent  # ...\anaconda3\envs\auto instead of the default ESRI\conda\envs
    conda_bat = env_prefix.parent.parent / "condabin" / "conda.bat"

    cmd = [str(conda_bat), "run", "--no-capture-output", "-p", str(env_prefix),
           "python", "-u", "-m", "run.main", "-d", date_str, "-v", version, *(extra_args or [])]
    child_env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
    logger.info(f"Running: {' '.join(cmd)} (cwd={PROJECT_ROOT})")

    proc = subprocess.Popen(
        cmd,
        cwd=PROJECT_ROOT,
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        shell=True,
    )

    stderr_lines = []

    def pump(stream, log_fn, sink=None):
        for raw in iter(stream.readline, ""):
            line = raw.rstrip("\r\n").split("\r")[-1]  # drop carriage-return redraws from progress bars
            if not line.strip():
                continue
            log_fn(line)
            if sink is not None:
                sink.append(line)
        stream.close()

    threads = [
        threading.Thread(target=pump, args=(proc.stdout, logger.info)),
        threading.Thread(target=pump, args=(proc.stderr, logger.warning, stderr_lines)),
    ]
    for t in threads:
        t.start()
    proc.wait()
    for t in threads:
        t.join()

    return proc.returncode, "\n".join(stderr_lines)

def run_pipeline(args, cfg, date_str, version, logger) -> int:
    """
    The git pull + retry loop. Returns 0 on success, 1 on failure (stuck).
    """
    date_int = int(date_str)

    # Pull latest code
    if not git_pull(logger):
        return 1

    if not version in ["provisional","fsca_updated","final"]:
        raise ValueError(f"Invalid version: {version}. Options: 'provisional', 'fsca_updated', 'final'")

    cp_path = checkpoint_file(date_int, cfg, version)
    logger.info(f"Checkpoint file expected at: {cp_path}")

    prev_steps, prev_updated, prev_stderr = None, None, None
    attempt = 0

    while attempt <= cfg.max_retries:
        if attempt > 0:
            logger.info(f"Retry attempt {attempt}/{cfg.max_retries}...")

        # -r only applies to the first attempt; retries resume from the checkpoint it creates
        extra = ["-r"] if (args.restart and attempt == 0) else []

        # Run the pipeline once
        returncode, stderr_text = run_once(date_str=date_str, version=version, logger=logger, extra_args=extra)

        # Success
        if returncode == 0:
            logger.info(f"Pipeline completed successfully for {date_str} {version}.")
            return 0

        # Failure
        cur_steps, cur_updated = read_checkpoint(cp_path)
        cur_stderr = stderr_tail(stderr_text, cfg.stderr_tail_lines)
        logger.warning(
            f"Attempt {attempt} failed (exit {returncode}). "
            f"completed_steps={cur_steps}, last_updated={cur_updated}"
        )

        if attempt > 0:
            # Check if the error is the same as the previous error (stuck-detection)
            same_checkpoint = (cur_steps == prev_steps) and (cur_updated == prev_updated)
            same_error = (cur_stderr == prev_stderr) and cur_stderr != ""
            if same_checkpoint and same_error:
                flag_stuck(
                    date_str,
                    reason=(
                        "No checkpoint progress (same completed_steps/last_updated) "
                        "AND identical stderr tail on consecutive attempts. Likely a "
                        f"persistent failure on the step after "
                        f"'{cur_steps[-1] if cur_steps else 'the start of the run'}'.\n"
                        f"stderr tail:\n{cur_stderr}"
                    ),
                    logger=logger,
                    cfg=cfg,
                    version=version,
                )
                return 1

        prev_steps, prev_updated, prev_stderr = cur_steps, cur_updated, cur_stderr
        attempt += 1

        # Retry from last checkpoint
        if attempt <= cfg.max_retries:
            logger.info(f"Waiting {cfg.retry_delay_s}s before retrying...")
            time.sleep(cfg.retry_delay_s)

    flag_stuck(
        date_str,
        reason=(
            f"Exceeded MAX_RETRIES ({cfg.max_retries}) without success and without a "
            f"repeated-error match. Last stderr tail:\n{prev_stderr}"
        ),
        logger=logger,
        cfg=cfg,
        version=version,
    )
    return 1


def main():
    args = parse_args()

    # Read config from .env
    cfg = Config()

    # Get version
    version = args.version
    if not version:
        version = "provisional"

    # Use the specified date, otherwise default to yesterday
    if args.date:
        date_str = args.date
    else:
        if version == "provisional":
            date_str = (dt.now() - timedelta(days=1)).strftime("%Y%m%d")
        else:
            date_str = (dt.now() - timedelta(days=7)).strftime("%Y%m%d")
    date_int = int(date_str)

    # Set up logger
    logger = setup_logging(date_str, cfg, version)
    logger.info(f"=== Starting SWE_Fusion pipeline for {date_str} {version} ===")

    exit_code = 1  # Assume failure unless run_pipeline says otherwise
    try:
        exit_code = run_pipeline(args, cfg, date_str, version, logger)
    except Exception:
        # Anything unexpected in the wrapper itself still gets logged so parse_log can see it
        logger.exception("Unhandled exception in scheduled_run")
    finally:
        # Always summarize the log and send the notification, regardless of outcome
        try:
            logger.info("Parsing log and sending status notification...")
            parse_log(date_int, cfg, version, notify=True)
        except Exception:
            logger.exception("parse_log failed")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())